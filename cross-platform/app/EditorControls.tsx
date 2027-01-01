import { adoptLabel } from './FrameFilters';
import { steppedZoom, MIN_ZOOM, zoomLabel, MAX_ZOOM } from './viewport';
import { type Trainer } from './useTrainer';

/** Previous, next, confirm, remove and zoom below the picture. */
export default function EditorControls({ trainer }: { trainer: Trainer }) {
  const {
    adoptCandidate, applyView, chooseFrame, ft, h, isWorking, language, navFrames, navIndex, removeFrame,
    selectedFrame, t, toggleEmpty, viewRef, zoom, zoomBy,
  } = trainer;

  // Type a number and press Enter to go to that picture; leaving the field shows the current one again.
  function jump(field: HTMLInputElement) {
    const wanted = Math.round(Number(field.value));
    const frame = navFrames[Math.min(navFrames.length, Math.max(1, wanted)) - 1];
    if (wanted && frame && frame.id !== selectedFrame?.id) chooseFrame(frame.id);
  }

  return <div className="editor-controls"><button data-hint={h.previous} type="button" onClick={() => navFrames[navIndex - 1] && chooseFrame(navFrames[navIndex - 1].id)} disabled={!navFrames[navIndex - 1]}>←</button><strong><input key={navIndex} className="frame-number" inputMode="numeric" aria-label={`1–${navFrames.length}`} defaultValue={navIndex + 1} size={String(navFrames.length).length} onFocus={(event) => event.target.select()} onBlur={(event) => { event.target.value = String(navIndex + 1); }} onKeyDown={(event) => { if (event.key === 'Enter') { jump(event.currentTarget); event.currentTarget.blur(); } else if (event.key === 'Escape') event.currentTarget.blur(); }} /> / {navFrames.length}</strong><button data-hint={h.next} type="button" onClick={() => navFrames[navIndex + 1] && chooseFrame(navFrames[navIndex + 1].id)} disabled={!navFrames[navIndex + 1]}>→</button><span className="instruction">{t.drag}</span>{selectedFrame && selectedFrame.reviewStatus === 'candidate' && !selectedFrame.heldOut && selectedFrame.annotations.length > 0 && <button data-hint={adoptLabel(language).hint} type="button" className="candidate-yes" onClick={() => void adoptCandidate()} disabled={isWorking}>✓ {adoptLabel(language).label}</button>}{selectedFrame && !selectedFrame.annotations.length && selectedFrame.reviewStatus !== 'candidate' && selectedFrame.reviewStatus !== 'reviewed' && <button data-hint={selectedFrame.emptyConfirmed ? h.emptyUndo : h.empty} type="button" className={selectedFrame.emptyConfirmed ? 'empty-frame confirmed' : 'empty-frame'} aria-pressed={Boolean(selectedFrame.emptyConfirmed)} onClick={() => void toggleEmpty()} disabled={isWorking}>{selectedFrame.emptyConfirmed ? `✓ ${ft.emptyDone}` : ft.empty}</button>}<button data-hint={h.removeFrame} type="button" className="remove-frame" onClick={() => void removeFrame()} disabled={isWorking}>⌫ {ft.remove}</button><div className="zoom-controls"><button data-hint={h.zoomOut} type="button" onClick={() => zoomBy(steppedZoom(viewRef.current.zoom, -1) / viewRef.current.zoom)} disabled={zoom <= MIN_ZOOM}>−</button><strong>{zoomLabel(zoom)}</strong><button data-hint={h.zoomIn} type="button" onClick={() => zoomBy(steppedZoom(viewRef.current.zoom, 1) / viewRef.current.zoom)} disabled={zoom >= MAX_ZOOM}>+</button><button data-hint={h.resetView} type="button" className="reset" onClick={() => applyView({ zoom: 1, pan: { x: 0, y: 0 } })}>{t.reset}</button></div></div>;
}
