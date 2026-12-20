# Reco Trainer AI – notes for Claude

## Rules
- **No personal data in git**: no user names, e-mail addresses, absolute local paths (`/Users/...`,
  `/Volumes/...`, `C:\Users\...`), tester names, or machine-specific settings. Check `git diff --cached`
  before every commit. Stage files by name, never `git add -A`.
- Local-only files that must never be committed: dev start scripts for private ports
  (`Start Reco Trainer AI (*).command`), `*.pid` files, handoff notes with local paths.
- Work on a feature branch, not on `main`. One logical step per commit.

## Checks before a commit (from the repo root)
- Python: `python3 -m unittest discover -s cross-platform/tests -p "test_*.py"` (needs Pillow and numpy;
  use a throw-away venv outside the repo).
- Frontend, in `cross-platform/`: `npm ci && npx tsc --noEmit && npx vite build`.
- In an old Linux Python (3.10) some tests fail for environment reasons only; compare with the unchanged repo.

## Layout and traps
- `cross-platform/local_worker.py`: loopback HTTP server and job manager. **Started as a script**
  (`python local_worker.py`), so it runs as `__main__`. A module that does `import local_worker` would load a
  second copy with its own `STATE`. Do not create import cycles with it.
- `cross-platform/ml_worker.py`: runs as a subprocess inside the ML venv. Modules it imports may only use
  packages that venv has; keep heavy imports out of module level.
- **Shipped Python files are listed by hand in two places**: `Dockerfile` and `scripts/build-payload.sh`
  (checked by `tests/test_launcher_contract.py`). Add every new module to all three.
  `scripts/package-platforms.sh` instead copies the whole folder with rsync, so untracked local files in
  `cross-platform/` end up in the release zips: remove them or add an `--exclude` before packaging.
- Tests patch names directly on `local_worker` (about 85 `mock.patch` calls, mostly `run_logged`, `ml_venv`,
  `STATE`, `find_ml_worker`). Moving a function to another module breaks those patches unless the name stays
  importable from `local_worker` and callers still look it up there.
- SAM 3 runs in its own venv (must not break RF-DETR training). Its weights are under Meta's SAM License:
  opt-in in the dialog, never bundled. Everything else is Apache/MIT.

## Labeling (one path, replaces the old auto-label button)
- Job `ml-labeling` (`ml_labeling_job` in `ml_labeling.py`): methods `sam3` (`sam3_labeler.py label`), `model` (`ml_worker.py ml-label-detect`),
  then Qwen (`ml-label-verify`). `label_vote.py` holds the majority rule; only disputed boxes go to Qwen.
- Runs on project images set `mlLabeling.existing`: their files and earlier boxes must never be changed or deleted.
- "Extend dataset" and the independent test (`expand_dataset`) call the same job with scope `candidates`.
- "Ball only when your model finds it too" (`ballNeedsModel`, on by default, `--ball-needs-model`): a ball only SAM 3 finds is left out where the own model knows the ball. A tester measured 56 to 6 false balls at 0.35, 85 to 74 found of 94.
- Referee clothing (`referees_by_clothing`) is only a hint for models that never learned referees; it overrules nobody.

## Two interfaces (transition)
- `App.tsx` shows `ClassicView` (default) or `StepsView` (four steps: `StepVideos`, `StepLabel`, `StepCheck`, `StepTrain`);
  the choice is stored in the browser (`reco-interface-v1`). Both get the same `useTrainer()`: state and actions, no markup.
- Shared building blocks: `FrameStage`, `EditorToolbar`, `EditorControls`, `FrameList`, `ReviewBars`, `ModelLibrary`, `ToolView`,
  `AppDialogs`, `FieldGeometryEditor`. A change there has to be checked in both interfaces.
- Looks of the new interface (`LookPicker.tsx`, `looks.css`): Modern (default, = `steps.css`), Peaches, Doors, Pinguin. `data-look` is on `<html>` only while
  `StepsView` is open. In `steps.css` use the values (`--note`, `--done`, `--on-accent`, `--title-font`, `--radius-*`) instead of fixed colours; colours drawn on pictures stay fixed.
- Words of the new interface are in `stepText.ts` (four languages). German addresses the user with "du".
- `RecoView` (ball tracking) shows what the Reco app will do, and must never be better than Reco. It only takes the two camera videos
  and Reco's calibration file: `reco_view.py` (ML venv: lens, shared view, field outline, ball rules, search with the exported file),
  `reco_watch.py` (job, chosen files, `/api/reco-view*`, `.runtime/reco-view`). Reco searches each raw camera picture whole, never a
  panorama, no tiles, no smoothing when it shrinks the picture (`reco_export.letterbox_image` does the same). Between two searches
  Reco counts the old finds again for every picture. Reco is AGPL: only its behaviour was rebuilt, no code copied. Finding images for labeling is `HardCasesView`
  with `hard_cases.py` (`/api/hard-cases/*`): short moments spread over whole videos, one picture per mistake, answers kept in
  `.runtime/hard-cases`. Adopted pictures stay candidates until the own model has marked the other classes, so half-marked pictures never train.
  It uses `find-balls-closely` (whole picture plus the labeling tiles). Square tiles find more balls than tiles shaped like the video.
- Training (`training_tiles.py`): wide pictures train whole and in 1008 tiles, in all splits; `--no-tiles` switches it off. Squeezed whole,
  a ball of a 3840x1040 video is about 3x11 pixels. Measured on 16 held-out pictures with 32 balls: ball AP50 0.16 before, 0.60 with tiles
  (1008), 0.79 when detecting in 672 tiles (`DETECTOR_TILE`, used by labeling). Training in 672 tiles was no better and slower; folding the
  panorama into two halves on top of each other did not help. Whole panorama only: 0.06 before, 0.21 with tiles.
  A model that looks at more pixels than 672 gets tiles of its own input size (`detector_tile`): a tester's YOLO at 1920 found
  79 of 94 balls with 87 false boxes in 672 tiles, 71 with 15 false in 1920 tiles.
  `trainingSummary.tiled` marks such models: their stored scores are not comparable with untiled ones, so `promote_if_better` measures both.
- Measured as Reco sees it, two 10 s stretches of one match, RF-DETR small, 25 epochs, 59 camera images: trained whole only the ball was
  never followed; trained with tiles 43-51 % of the time, all 28 samples looked at were the ball. Trained with tiles on panoramas 77-81 %,
  but 8 of 28 samples were no ball. YOLO26 small at 1280 was no better on 31 held-out balls.
- Models are compared on what Reco would see (`run_benchmark_pass`, `camera_views`): whole camera pictures; a panorama (wider than 2.4)
  is taken in parts shaped like camera pictures. The Reco export of a panorama project is built for 16:9, not for the panorama.
- Tools in the new interface: `CompareModels` (one button freezes the checked test images and compares; ball and puck are also counted by
  centre distance and by size, `small_object_check`, because IoU 0.5 fails boxes of a few pixels) and `RecoView`. The old
  `BenchmarkPanel` and `BallTrackingPlayer` stay for the old interface; tracking logic is shared in `useBallTracking`. Augmentation Studio is unchanged.
- Field editor: "hide players" (`/api/clear-view`, `clear_view.py`, pictures in `field_detect.py`) is the median of project images of the
  video with known boxes left out, or of moments read from the video when there are few; kept in `.runtime/clear-view`. A moving camera is
  noticed and the original stays. On by default, choice stored in the browser; automatic finding uses it too.
- The old interface shows `RecoView` too ("Simulate ball tracking"); the earlier simulation on one video is its second tab (`ToolView.Tracking`).
- Sharing a dataset without personal data: `privacy_clean.py` (ML venv: people, body pose, smoothing, removal with LaMa), `share_export.py` (draft and
  answers in `.runtime/share`, `/api/share*`), `ShareView`. `ml_worker.py share-clean` prepares, `export-dataset --draft` writes only images a person approved
  and whose picture and boxes are unchanged since. Raise `privacy_clean.VERSION` when cleaning changes. Without a switch nothing is generated.
  With FLUX painting over the original looks good and keeps positions, but the model sees the real faces and nobody can show that the new one is
  not them, so the review compares with the original; painting from the cleaned picture leaves grey heads, changes team colours and puts players in referee shirts, at one to four minutes per picture.
  Measured as Reco sees it (three 10 s stretches, 59 training images): followed 44/30/52 % with a model from cleaned images, 42/22/50 % from the originals,
  41 of 42 samples the ball, but only with the threshold set on original images (0.50). Set on cleaned ones it was 0.10 and most samples were no ball.
  Switches `hall` / `court` / `players` (`scene_swap.py`, kept in the draft as `swap`, with `adults` = video ids): FLUX.2 klein through `flux_scene.py` in its own
  venv (`share_export.ensure_flux`, diffusers, no ComfyUI). The hall is painted from the empty view of the video (nobody in it), players with the method of the
  earlier AI export: seven steps, the first two skipped, pasted back only around their boxes. **New players only in videos confirmed to show only adults, also on the server side;**
  never weaken that. Others stay smoothed. **FLUX never sees writing:** shirts are smoothed before (`clean(bodies=False)`), because it copied a club name and real numbers. Near faces also came back with only other hair, so people above `HEAD_FROM` get a head painted from scratch (`heads`, four steps, none skipped) over a smoothed one; the nearest (`NEAR`) are always outlined.
  FLUX paints the head as large as the smoothed patch, which is larger than the head: the new head is measured with the body pose
  and scaled to the real one's size and place (`fitting_heads`), the rest of the patch is filled from around it (`_keep_person`).
  One still more than `HEAD_GROWTH` too large after a second seed is outlined.
  Raise `scene_swap.VERSION` when the hall or everything changes, `PLAYERS_VERSION` when only the players do. A drawn hall without a model was tried and looked artificial.
  Measured as Reco sees it (six 10 s stretches, 59 training images, up to 14 samples each looked at): the model from FLUX images claimed the ball 50-96 % of the time, but only 27 of 84 samples
  were the ball (mostly sports bags, which the painted halls do not have); originals 79 of 84, smoothed images 74 of 84. A mix with real images is not measured.
  `anonymize.py` is the older, weaker blur; it only serves the training option "anonymized training images" and must not be used for sharing.
- ZIP for testers: `scripts/package-tester.sh <folder>` (one ZIP for three systems, guides in `scripts/tester/`). It packs only files git knows.
- The picture editor's shortcuts are global; `setEditorKeys(false)` keeps them off where no picture is edited.
- Browser tests after a build (need Playwright, not part of the Python run): `tests/editor-ui.mjs`, `tests/steps-ui.mjs`.
- Class names are ours and fixed per sport. Foreign names are only dealt with at import: `/api/import-classes` opens the picker and
  reads them (`import-classes` in `ml_worker.py`, `onnx_info.py` for ONNX without extra packages), `ImportClassesDialog` asks, the
  import itself takes the remembered path (`chosen`). `-` in an ONNX package's `classNames` is a class left out.
- The working folder is the project (header: `ProjectMenu`; list in `projects.json` in the app data folder, `project_store.py`). Videos
  can be anywhere and are never copied, changed or deleted: `videoSources` in project.json remembers where they were, `more-images`
  asks for the file when it has moved. The new interface has no "prepare/refresh"; the old one still has.
- Removing a video (`remove_video` in `project_store.py`) moves its images to `removed/` in the project; `restore_video` brings the last
  one back. The role per video (`videoRoles`) can be chosen on the video card and in the image list.
- "Add videos" (`AddVideosDialog`, job `add-videos`) only takes images; labeling them is the next step.
- Refreshing the working folder (`extract_project`) must keep every image somebody worked on and every other key of project.json.
  Boxes belong to a moment of the video, never to the n-th image.

## Refactoring plan (clean up the two big files)
1. Step 0 (done): `worker_base.py` holds what works without `STATE` (files, cancel, child processes, Python
   environments). It must never import `local_worker`.
   Also done: `worker_state.py` holds `STATE`, `localized` and the change notification; `status_snapshot()`
   stays in `local_worker.py`. All test copies of the worker share one `STATE`, so tests must undo changes.
   Also done: `graphics_card.py` holds which card there is, the AMD/Intel choice and the ROCm state. Its functions
   look each other up there, so tests patch them on `graphics_card` (and on `local_worker` too if that calls them).
   Also done: `worker_run.py` runs the helper programs (`run_logged`, `run_json`, `find_ml_worker`, `system_python`),
   `gpu_jobs.py` holds the AMD setup, card test and diagnosis report. Both need things from `local_worker` (job list,
   "Set up ML"), which hands them over once with `gpu_jobs.connect()` instead of being imported.
   `video_files.py` (length, size, extraction), `project_store.py` (project.json, classes, model library) and
   `torch_setup.py` (CUDA/CPU repair) are shared helpers below the jobs. `ml_labeling.py` holds the labeling job;
   only its folder dialog (`ml_labeling_select`) is still in `local_worker.py`.
2. Next sections, one per commit: tracking simulation, then extraction and "Extend dataset".
3. In `ml_worker.py`: model registry, dataset export, consistency check.
4. Last: split the long functions (`Handler`, `ml_action`, `train`).
Each step: tests, `tsc` and the build must be green before committing. Pure moves must not change behaviour.
