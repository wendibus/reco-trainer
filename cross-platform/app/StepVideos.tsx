import { useEffect, useState } from 'react';
import MoreImagesDialog from './MoreImagesDialog';
import { ProjectList } from './ProjectMenu';
import RemoveVideoDialog from './RemoveVideoDialog';
import { roleText, splitText, type SplitRole } from './SplitView';
import { stepText } from './stepText';
import type { StepProps } from './StepsView';

/** Step 1: the videos of the project with their field outline. */
export default function StepVideos({ trainer, go, onNewProject }: StepProps) {
  const {
    chooseImport, api, at, chooseNewVideos, fieldFor, folderName, frames, framesReady, h, isWorking, language,
    setFieldEditorOpen, setSelectedFrameID, startIndependentValidation, t, videoNames,
    withFieldOffer, moreImages, post, removedVideo, removeVideo, restoreVideo, chooseVideoRole, worker, workerOnline, x,
  } = trainer;
  const s = stepText[language];
  const missing = videoNames.filter((name) => !fieldFor(name));
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [waiting, setWaiting] = useState(0);
  const [more, setMore] = useState<{ id: string; name: string; images: number } | null>(null);

  const [removing, setRemoving] = useState<{ name: string; ids: string[]; images: number; labelled: number; test: boolean } | null>(null);
  const trainingVideos = new Set(frames.filter((frame) => frame.videoID && !frame.heldOut && !frame.videoID.startsWith('import-')).map((frame) => frame.videoID));

  // Videos somebody put into the working folder: offered, never taken without asking.
  useEffect(() => {
    if (!folderName || isWorking) return;
    let active = true;
    post('/api/working-videos').then((result) => { if (active) setWaiting(Number((result as { count?: number }).count) || 0); }, () => undefined);
    return () => { active = false; };
  }, [worker?.selectedFolder, isWorking, frames.length]);

  function openField(name: string) {
    // From the middle of the video: the first picture is often a title.
    const own = frames.filter((frame) => (frame.videoName ?? '') === name);
    if (!own.length) return;
    setSelectedFrameID(own[Math.floor(own.length / 2)].id);
    setFieldEditorOpen(true);
  }

  const add = <div className="steps-add"><svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true"><path d="M17 3v28M3 17h28" stroke="currentColor" strokeWidth="4" /></svg><strong>{s.add}</strong>
    <div>
      <button data-hint={s.addFilesHint} type="button" className="secondary-button" onClick={() => void chooseNewVideos('files')} disabled={!workerOnline || isWorking}>{s.addFiles}</button>
      <button data-hint={s.addFolderHint} type="button" className="secondary-button" onClick={() => void chooseNewVideos('folder')} disabled={!workerOnline || isWorking}>{s.addFolder}</button>
      <button data-hint={s.addImagesHint} type="button" className="secondary-button" onClick={() => void chooseImport('dataset', false, true)} disabled={!workerOnline || isWorking}>{s.addImages}</button>
    </div>
  </div>;

  const undo = removedVideo !== null && <div className="steps-undo" role="status"><span>{s.removedVideo(removedVideo)}</span><button data-hint={s.undoRemoveHint} type="button" className="secondary-button" onClick={() => void restoreVideo()} disabled={isWorking}>{s.undoRemove}</button></div>;
  const offer = waiting > 0 && <div className="steps-offer"><span>{s.waiting(waiting)}</span><button data-hint={s.waitingHint} type="button" onClick={() => void chooseNewVideos('working')} disabled={isWorking}>{s.look}</button></div>;

  if (!folderName) return <div className="steps-empty">
    <h2>{s.startTitle}</h2>
    <p>{s.startIntro}</p>
    <div className="steps-start"><ProjectList trainer={trainer} onNew={() => onNewProject?.()} /></div>
  </div>;
  // Wider than any single camera: a stitched picture, which Reco itself never searches.
  const panoramas = frames.length > 0 && frames.every((frame) => frame.width / frame.height > 2.4);
  if (!framesReady) return <div className="steps-empty">
    <h2>{folderName}</h2>
    <p>{s.addIntro}</p>
    {undo}
    {offer}
    {add}
  </div>;

  return <>
    <div className="steps-scroll"><div className="steps-content">
      <div className="steps-title"><div><h2>{s.videosTitle}</h2><p>{s.videosIntro}</p></div></div>
      {undo}
      {offer}
      {panoramas && <div className="steps-tip"><div><h3>{s.panorama}</h3><p>{s.panoramaHint}</p></div></div>}
      <ul className="steps-videos">
        {videoNames.map((name) => {
          const own = frames.filter((frame) => (frame.videoName ?? '') === name);
          const middle = own[Math.floor(own.length / 2)];
          const outline = fieldFor(name)?.corners;
          const source = own[0].videoID;
          const extendable = source && !source.startsWith('import-') && !own.some((frame) => frame.mlLabeling?.crop);
          const ids = [...new Set(own.flatMap((frame) => frame.videoID ? [frame.videoID] : []))];
          const onlyTest = own.every((frame) => frame.heldOut);
          const trains = [...new Set(own.filter((frame) => !frame.heldOut).map((frame) => frame.videoID))];
          const roleID = trains.length === 1 && trainingVideos.size > 1 && trainingVideos.has(trains[0]) ? trains[0] : undefined;
          const now = own.map((frame) => worker?.splits?.roles[frame.id]).find(Boolean);
          const roles = splitText[language].roles;
          return <li key={name} className="steps-card"><button data-hint={s.fieldOpen} type="button" className="steps-video" onClick={() => openField(name)} disabled={isWorking}>
            <span className="steps-video-image" style={{ aspectRatio: `${middle.width} / ${middle.height}` }}>
              <img src={`${api}/api/frame?id=${encodeURIComponent(middle.id)}&s=${middle.width}x${middle.height}`} alt="" loading="lazy" />
              {outline && <svg viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true"><path fillRule="evenodd" d={`M0 0H1V1H0Z M${outline.map(([px, py]) => `${px} ${py}`).join('L')}Z`} /><polygon points={outline.map((point) => point.join(',')).join(' ')} vectorEffect="non-scaling-stroke" /></svg>}
            </span>
            <span className="steps-video-text"><strong>{name || x.fieldSet}</strong><small>{s.images(own.length)}</small><em className={outline ? '' : 'missing'}>{outline ? s.fieldOk : s.fieldMissing}</em></span>
          </button>
          {onlyTest ? <p className="steps-role">{s.onlyTest}</p> : roleID && <label className="steps-role" data-hint={roleText[language].hint}>{s.useFor}<select value={worker?.videoRoles?.[roleID] ?? 'auto'} disabled={isWorking} onChange={(event) => void chooseVideoRole(roleID, event.target.value as SplitRole | 'auto')}>
            <option value="auto">{roleText[language].auto}{now && !worker?.videoRoles?.[roleID] ? ` (${roles[now]})` : ''}</option>
            {(['train', 'valid', 'test'] as SplitRole[]).map((role) => <option key={role} value={role}>{roles[role]}</option>)}
          </select></label>}
          <div className="steps-card-actions">{extendable && <button data-hint={s.moreImagesHint} type="button" className="steps-link" onClick={() => setMore({ id: source, name, images: own.length })} disabled={isWorking}>{s.moreImages}</button>}
            {ids.length > 0 && <button data-hint={s.removeVideoHint} type="button" className="steps-link" onClick={() => setRemoving({ name, ids, images: own.length, labelled: own.filter((frame) => frame.annotations.length || frame.emptyConfirmed).length, test: own.some((frame) => frame.heldOut) })} disabled={isWorking}>{s.removeVideo}</button>}
          </div></li>;
        })}
        <li>{add}</li>
      </ul>
      <details className="steps-advanced" open={advancedOpen} onToggle={(event) => setAdvancedOpen(event.currentTarget.open)}><summary>{s.advanced}</summary>
        <div className="steps-actions">
          <button data-hint={at.independentDetail} type="button" className="secondary-button" onClick={() => withFieldOffer(() => void startIndependentValidation())} disabled={isWorking}>{s.independent}</button>
        </div>
      </details>
    </div></div>
    {removing && <RemoveVideoDialog name={removing.name} images={removing.images} labelled={removing.labelled} test={removing.test} language={language} onCancel={() => setRemoving(null)} onRemove={async () => { await removeVideo(removing.name, removing.ids); setRemoving(null); }} />}
    {more && <MoreImagesDialog name={more.name} images={more.images} language={language} onCancel={() => setMore(null)} onStart={async (count, locate, part) => { const moved = await moreImages(more.id, count, locate, part); if (!moved) setMore(null); return moved; }} />}
    <footer className="steps-bar"><p>{missing.length ? s.missingFields(missing.length) : s.videosReady}</p>
      {missing.length > 0 && <button data-hint={h.field} type="button" className="secondary-button" onClick={() => go(1)}>{s.toLabel}</button>}
      {missing.length > 0 ? <button data-hint={h.field} type="button" className="primary-button" onClick={() => openField(missing[0])} disabled={isWorking}>{s.setField}</button>
        : <button data-hint={s.toLabel} type="button" className="primary-button" onClick={() => go(1)}>{s.toLabel}</button>}
    </footer>
  </>;
}
