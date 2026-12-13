import { viewBox as frameViewBox } from './viewport';
import { categoryColor, type Handle, type Trainer } from './useTrainer';

/** The picture with its boxes: draw, move, resize, zoom and pan. Shared by both interfaces. */
export default function FrameStage({ trainer }: { trainer: Trainer }) {
  const {
    api, categoryName, endPointer, frameSize, gesture, labelStyle, movePointer, pan, px, reviewProposal,
    selectedAnnotationID, selectedFrame, setMode, setSelectedAnnotationID, shown, startBox, startPointer,
    startResize, svgRef, toolMode, viewportRef, viewportSize, zoom,
  } = trainer;

  if (!selectedFrame) return null;
  return <div ref={viewportRef} className="local-frame-viewport"><svg ref={svgRef} className={`local-frame-canvas mode-${toolMode}`} viewBox={frameViewBox(viewportSize, frameSize, { zoom, pan })} preserveAspectRatio="xMinYMin meet" aria-label={`${selectedFrame.videoName} ${selectedFrame.timestamp.toFixed(1)}s`} onPointerDown={startPointer} onPointerMove={movePointer} onPointerUp={(event) => void endPointer(event)} onPointerCancel={(event) => void endPointer(event)}><image className={px < .34 ? 'local-frame-image pixelated' : 'local-frame-image'} href={`${api}/api/frame?id=${encodeURIComponent(selectedFrame.id)}&s=${selectedFrame.width}x${selectedFrame.height}`} x={0} y={0} width={selectedFrame.width} height={selectedFrame.height} preserveAspectRatio="none" />
            {shown.map((box) => <g key={box.id} className={`annotation-box ${box.source === 'auto' ? 'automatic' : ''} ${selectedAnnotationID === box.id ? 'selected' : ''}`} style={{ '--box-color': categoryColor(box.category) } as React.CSSProperties} onPointerDown={(event) => startBox(event, box)} role="button" tabIndex={0} aria-label={categoryName(box.category)} aria-pressed={selectedAnnotationID === box.id} onKeyDown={(event) => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); event.stopPropagation(); setSelectedAnnotationID(box.id); setMode('select'); } }}><rect x={box.x} y={box.y} width={box.width} height={box.height} /><text x={box.x} y={Math.max(12 * px, box.y - 4 * px)} style={labelStyle}>{categoryName(box.category)}{box.confidence != null ? ` ${Math.round(box.confidence * 100)}%` : ''}</text>{selectedAnnotationID === box.id && (['nw', 'ne', 'sw', 'se'] as Handle[]).map((handle) => { const size = 9 * px; const cx = handle.includes('w') ? box.x : box.x + box.width; const cy = handle.includes('n') ? box.y : box.y + box.height; return <rect key={handle} className={`resize-handle handle-${handle}`} x={cx - size / 2} y={cy - size / 2} width={size} height={size} onPointerDown={(event) => startResize(event, box, handle)} />; })}</g>)}
            {gesture?.type === 'draw' && <rect className="draft-box" x={gesture.x} y={gesture.y} width={gesture.width} height={gesture.height} />}
            {reviewProposal && selectedFrame.annotations.filter((box) => reviewProposal.remove.has(box.id)).map((box) => <rect key={`remove-${box.id}`} className="suggest-remove" x={box.x} y={box.y} width={box.width} height={box.height} />)}
            {reviewProposal && reviewProposal.add.map((box) => <g key={box.id} className="suggest-add"><rect x={box.x} y={box.y} width={box.width} height={box.height} /><text x={box.x} y={Math.max(12 * px, box.y - 4 * px)} style={labelStyle}>+ {categoryName(box.category)}{box.confidence != null ? ` ${Math.round(box.confidence * 100)}%` : ''}</text></g>)}
          </svg></div>;
}
