import { SplitFilter, VideoRoles, roleOf, splitText } from './SplitView';
import { adoptLabel, FrameFilters, ClassDots } from './FrameFilters';
import { categoryColor, type Trainer } from './useTrainer';

/** The pictures of the project with their filters. */
export default function FrameList({ trainer }: { trainer: Trainer }) {
  const {
    adoptAllCandidates, adoptableCandidates, api, at, chooseFrame, chooseVideoRole, effectiveFilter, expected,
    flaggedFrames, flaggedOnly, frames, framesReady, h, incompleteIds, isFlaggedForReview, isWorking,
    jumpToPendingAuto, language, listedFrames, pendingAutoFrames, projectClasses, refine, removableUnlabelled,
    removeUnlabelledFrames, reviewFlagLabel, reviewing, rl, selectedFrame, setFlaggedOnly, setRefine,
    setSplitFilter, showFlagged, t, worker,
  } = trainer;

  return <>
    {flaggedFrames.length > 0 && <div className="flagged-tools"><button data-hint={h.reviewFlagged} type="button" className="secondary-button" onClick={() => showFlagged(reviewing && selectedFrame ? selectedFrame.id : flaggedFrames[0].id)} disabled={isWorking}>⚠️ {rl.review(flaggedFrames.length)}</button><label className="cuda-toggle" data-hint={h.flaggedOnly}><input type="checkbox" checked={flaggedOnly} onChange={(event) => setFlaggedOnly(event.target.checked)} />{rl.only}</label></div>}{framesReady && <SplitFilter language={language} splits={worker?.splits} frameIds={frames.map((frame) => frame.id)} autoCount={pendingAutoFrames.length} unlabelledCount={removableUnlabelled.length} adoptable={adoptableCandidates.length} adoptText={{ label: adoptLabel(language).all, hint: adoptLabel(language).allHint }} onAdopt={() => void adoptAllCandidates()} value={effectiveFilter} onChange={setSplitFilter} onNextAuto={jumpToPendingAuto} onRemoveUnlabelled={() => void removeUnlabelledFrames()} />}{framesReady && <FrameFilters language={language} classes={projectClasses} expected={expected} incompleteCount={incompleteIds.size} refine={refine} shown={listedFrames.length} total={frames.length} onChange={setRefine} />}{framesReady && <VideoRoles language={language} frames={frames} splits={worker?.splits} videoRoles={worker?.videoRoles} busy={isWorking} onChange={(videoID, role) => void chooseVideoRole(videoID, role)} />}<div className="frame-list">{framesReady ? listedFrames.map((frame) => <button data-hint={h.frame} type="button" className={`${selectedFrame?.id === frame.id ? 'frame active' : 'frame'} ${frame.reviewStatus === 'candidate' ? 'candidate' : ''}`} key={frame.id} onClick={() => chooseFrame(frame.id)}><img className="frame-thumb" src={`${api}/api/frame?id=${encodeURIComponent(frame.id)}&s=${frame.width}x${frame.height}`} alt="" loading="lazy" decoding="async" />{isFlaggedForReview(frame) && <span className="frame-flag" data-hint={(frame.reviewFlags ?? []).map(reviewFlagLabel).join(', ')}>⚠️</span>}<span>{frame.videoName}<small>{String(Math.floor(frame.timestamp / 60)).padStart(2, '0')}:{String(Math.floor(frame.timestamp % 60)).padStart(2, '0')} · {frame.annotations.length}<ClassDots names={projectClasses} colorOf={categoryColor} present={frame.annotations} />{frame.reviewStatus === 'candidate' ? ` · ${frame.heldOut ? at.independentQueue : at.queue}` : ''}{roleOf(worker?.splits, frame.id) ? <em className={`frame-role split-${roleOf(worker?.splits, frame.id)}`}>{splitText[language].roles[roleOf(worker?.splits, frame.id)!]}</em> : null}</small></span></button>) : <p className="empty-frames">{worker?.message || t.emptyFrames}</p>}</div>
  </>;
}
