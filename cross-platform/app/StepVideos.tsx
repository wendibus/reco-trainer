import { useState } from 'react';
import { stepText } from './stepText';
import type { StepProps } from './StepsView';

/** Step 1: the videos of the project with their field outline. */
export default function StepVideos({ trainer, go }: StepProps) {
  const {
    api, at, chooseFolder, chooseMlLabelingVideos, clampFrames, fieldFor, folderName, frames, framesPerVideo, framesReady, ft, h, isWorking, language,
    preparePreview, runML, setFieldEditorOpen, setFramesPerVideo, setSelectedFrameID, sport, startIndependentValidation, t, videoNames,
    withFieldOffer, worker, workerOnline, x,
  } = trainer;
  const s = stepText[language];
  const missing = videoNames.filter((name) => !fieldFor(name));
  const [advancedOpen, setAdvancedOpen] = useState(false);

  function openField(name: string) {
    const first = frames.find((frame) => (frame.videoName ?? '') === name);
    if (!first) return;
    setSelectedFrameID(first.id);
    setFieldEditorOpen(true);
  }

  const count = <label className="steps-field">{ft.count}<input type="number" min="4" max="5000" step="20" value={framesPerVideo} disabled={isWorking} onChange={(event) => setFramesPerVideo(clampFrames(Number(event.target.value)))} /></label>;

  if (!framesReady) return <div className="steps-empty">
    <h2>{folderName || s.noFolder}</h2>
    <p>{worker?.folderEmpty ? h.folderEmpty : folderName ? ft.countHint : s.noFolderHint}</p>
    {folderName && count}
    <div className="steps-actions">
      <button data-hint={h.chooseFolder} type="button" className={folderName ? 'secondary-button' : 'primary-button'} onClick={() => void chooseFolder()} disabled={!workerOnline || isWorking}>{folderName ? s.otherFolder : s.chooseFolder}</button>
      {folderName && <button data-hint={h.importDataset} type="button" className="secondary-button" onClick={() => void runML('/api/import-labels', { sport })} disabled={isWorking}>{s.importData}</button>}
      {folderName && <button data-hint={h.prepare} type="button" className="primary-button" onClick={() => void preparePreview()} disabled={isWorking}>{s.getImages}</button>}
    </div>
  </div>;

  return <>
    <div className="steps-scroll"><div className="steps-content">
      <div className="steps-title"><div><h2>{s.videosTitle}</h2><p>{s.videosIntro}</p></div>
        <button data-hint={h.chooseFolder} type="button" className="secondary-button" onClick={() => void chooseFolder()} disabled={!workerOnline || isWorking}>{s.otherFolder}</button>
      </div>
      <ul className="steps-videos">
        {videoNames.map((name) => {
          const own = frames.filter((frame) => (frame.videoName ?? '') === name);
          const middle = own[Math.floor(own.length / 2)];
          const outline = fieldFor(name)?.corners;
          return <li key={name}><button data-hint={s.fieldOpen} type="button" className="steps-video" onClick={() => openField(name)} disabled={isWorking}>
            <span className="steps-video-image" style={{ aspectRatio: `${middle.width} / ${middle.height}` }}>
              <img src={`${api}/api/frame?id=${encodeURIComponent(middle.id)}&s=${middle.width}x${middle.height}`} alt="" loading="lazy" />
              {outline && <svg viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true"><path fillRule="evenodd" d={`M0 0H1V1H0Z M${outline.map(([px, py]) => `${px} ${py}`).join('L')}Z`} /><polygon points={outline.map((point) => point.join(',')).join(' ')} vectorEffect="non-scaling-stroke" /></svg>}
            </span>
            <span className="steps-video-text"><strong>{name || x.fieldSet}</strong><small>{s.images(own.length)}</small><em className={outline ? '' : 'missing'}>{outline ? s.fieldOk : s.fieldMissing}</em></span>
          </button></li>;
        })}
        <li><button data-hint={s.addVideosHint} type="button" className="steps-add" onClick={() => void chooseMlLabelingVideos()} disabled={!workerOnline || isWorking}><svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true"><path d="M17 3v28M3 17h28" stroke="currentColor" strokeWidth="4" /></svg><strong>{s.addVideos}</strong><small>{s.addVideosHint}</small></button></li>
      </ul>
      <details className="steps-advanced" open={advancedOpen} onToggle={(event) => setAdvancedOpen(event.currentTarget.open)}><summary>{s.advanced}</summary>
        {count}
        <div className="steps-actions">
          <button data-hint={h.prepare} type="button" className="secondary-button" onClick={() => void preparePreview()} disabled={!folderName || isWorking}>{t.refresh}</button>
          <button data-hint={h.importDataset} type="button" className="secondary-button" onClick={() => void runML('/api/import-labels', { sport })} disabled={isWorking || !folderName}>{s.importData}</button>
          <button data-hint={at.independentDetail} type="button" className="secondary-button" onClick={() => withFieldOffer(() => void startIndependentValidation())} disabled={isWorking}>{s.independent}</button>
        </div>
      </details>
    </div></div>
    <footer className="steps-bar"><p>{missing.length ? s.missingFields(missing.length) : s.videosReady}</p>
      {missing.length > 0 && <button data-hint={h.field} type="button" className="secondary-button" onClick={() => go(1)}>{s.toLabel}</button>}
      {missing.length > 0 ? <button data-hint={h.field} type="button" className="primary-button" onClick={() => openField(missing[0])} disabled={isWorking}>{s.setField}</button>
        : <button data-hint={s.toLabel} type="button" className="primary-button" onClick={() => go(1)}>{s.toLabel}</button>}
    </footer>
  </>;
}
