import ConsistencyReview from './ConsistencyReview';
import { adoptLabel } from './FrameFilters';
import { type Trainer } from './useTrainer';

/** Decisions for a picture that waits for review: flagged, independent test or candidate. */
export default function ReviewBars({ trainer }: { trainer: Trainer }) {
  const {
    adoptCandidate, advanced, at, candidates, confirmIndependentCandidate, decideConsistency, deleteFlaggedFrame,
    flaggedFrames, h, independentCandidates, isWorking, language, nextFlaggedAfter, reviewCandidate,
    reviewFlagLabel, reviewing, runML, selectedFrame, setMode, setSelectedAnnotationID, showFlagged,
    skipCandidate, x,
  } = trainer;

  return <>
        {reviewing && selectedFrame && <ConsistencyReview language={language} frame={selectedFrame} position={flaggedFrames.findIndex((frame) => frame.id === selectedFrame.id) + 1} total={flaggedFrames.length} missingSuggestions={flaggedFrames.filter((frame) => !frame.consistencySuggestion).length} busy={isWorking} flagLabel={reviewFlagLabel} onDecision={(decision, annotations) => void decideConsistency(decision, annotations)} onDelete={() => void deleteFlaggedFrame()} onSkip={() => { const next = nextFlaggedAfter(selectedFrame.id); if (next) showFlagged(next.id); }} onEdit={() => setMode('select')} onSuggest={() => void runML('/api/consistency-suggest', { tier: advanced.tier })} />}
        {selectedFrame?.reviewStatus === 'candidate' && selectedFrame.heldOut && <section className="candidate-review independent-review"><div><strong>{at.independentReview}: {independentCandidates.indexOf(selectedFrame) + 1} / {independentCandidates.length}</strong><small>{at.independentHint}</small></div><button data-hint={h.confirmIndependent} type="button" className="candidate-yes" onClick={() => void confirmIndependentCandidate()}>✓ {at.independentConfirm}</button><button data-hint={h.skip} type="button" onClick={() => void skipCandidate()}>{at.skip}</button>{selectedFrame.annotations.length > 0 && <button data-hint={adoptLabel(language).hint} type="button" className="candidate-yes" onClick={() => void adoptCandidate()}>✓ {adoptLabel(language).label}</button>}</section>}
        {selectedFrame?.reviewStatus === 'candidate' && !selectedFrame.heldOut && <section className="candidate-review"><div><strong>{at.queue}: {candidates.indexOf(selectedFrame) + 1} / {candidates.length}</strong><small>{at.needsBox} {at.hint}</small></div><button data-hint={h.ball} type="button" className="candidate-yes" onClick={() => void reviewCandidate('ball')}>✓ {at.ball}</button><button data-hint={h.noBall} type="button" className="candidate-no" onClick={() => void reviewCandidate('no-ball')}>× {at.noBall}</button><button data-hint={h.correct} type="button" onClick={() => { setSelectedAnnotationID(null); setMode('draw'); }}>⌖ {at.correct}</button><button data-hint={h.skip} type="button" onClick={() => void skipCandidate()}>{at.skip}</button></section>}
  </>;
}
