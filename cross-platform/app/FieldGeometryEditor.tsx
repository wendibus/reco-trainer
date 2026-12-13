import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { extraText, type ExtraLanguage } from './extraText';
import { hintText } from './hints';
import { clampZoom, fitScale, steppedZoom, zoomLabel, type Size } from './viewport';

/** Older projects may still carry realWidth/realLength; they are no longer used. */
export type FieldGeometry = { corners: number[][]; realWidth?: number; realLength?: number };

type Props = {
  language: ExtraLanguage;
  api: string;
  frame: { id: string; videoName: string; width?: number; height?: number };
  existing?: FieldGeometry | null;
  /** Number of videos in the project; from two on, the outline can be used for all of them. */
  videoCount: number;
  onSave: (geometry: FieldGeometry, applyToAll: boolean) => Promise<void>;
  /** Deletes the stored outline (this video, or all with applyToAll). */
  onRemove: (applyToAll: boolean) => Promise<void>;
  onCancel: () => void;
};

const MAX_POINTS = 32;
const CLEAR_VIEW_KEY = 'reco-field-clear-view';
const MIN_HIDE = 0.02;
type Rect = [number, number, number, number];
const EDGE_SNAP_PX = 8;
/** Free space around the image, so that its edge can be reached with the pointer. */
const STAGE_MARGIN = 24;
const KEY_STEPS: Record<string, [number, number]> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
const within = (value: number) => Math.min(1, Math.max(0, value));

/** True when two non-neighbouring edges of the closed outline cross (points clicked out of order). */
export function outlineCrosses(points: number[][]): boolean {
  const orientation = (a: number[], b: number[], c: number[]) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
  const count = points.length;
  for (let first = 0; first < count; first += 1) {
    for (let second = first + 1; second < count; second += 1) {
      if (second === first + 1 || (first === 0 && second === count - 1)) continue;
      const [a, b] = [points[first], points[(first + 1) % count]];
      const [c, d] = [points[second], points[(second + 1) % count]];
      if (orientation(c, d, a) * orientation(c, d, b) < 0 && orientation(a, b, c) * orientation(a, b, d) < 0) return true;
    }
  }
  return false;
}

/// Click at least four points along the field's edge on a reference frame; straight
/// lines join them into a closed outline. Points on the image edge cover a field that
/// leaves the frame. Points can be dragged, removed with a double-click and added in the middle
/// of an edge; the image fills the window and can be zoomed. Points are stored as
/// fractions (0..1) of the frame, the shape ml_worker.py's field_membership_checker() reads.
export default function FieldGeometryEditor({ language, api, frame, existing, videoCount, onSave, onRemove, onCancel }: Props) {
  const t = extraText[language];
  const [corners, setCorners] = useState<number[][]>(existing?.corners ?? []);
  const [saving, setSaving] = useState(false);
  const [applyToAll, setApplyToAll] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [imageFailed, setImageFailed] = useState(false);
  const [confirmRemove, setConfirmRemove] = useState(false);
  const imageRef = useRef<HTMLImageElement>(null);
  const dragIndex = useRef<number | null>(null);
  // A double-click on free space sets a point; its second click must not delete that point again.
  const firstClicked = useRef<number | null>(null);
  const [hidden, setHidden] = useState<Rect[]>([]);
  const [hiding, setHiding] = useState(false);
  const [draft, setDraft] = useState<Rect | null>(null);
  // The same picture without players and titles; the original stays until it is ready, and for good when it cannot be made.
  const [clearWanted, setClearWanted] = useState(() => { try { return window.localStorage.getItem(CLEAR_VIEW_KEY) !== 'off'; } catch { return true; } });
  const [clearImage, setClearImage] = useState<string | null>(null);
  const [clearProblem, setClearProblem] = useState<string | null>(null);
  const clearShown = clearWanted && clearImage !== null;
  const [finding, setFinding] = useState(false);
  const [found, setFound] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [stageSize, setStageSize] = useState<Size>({ width: 0, height: 0 });
  const [imageSize, setImageSize] = useState<Size>({ width: frame.width ?? 0, height: frame.height ?? 0 });
  const stageRef = useRef<HTMLDivElement>(null);
  // The image spot (fractions) that has to stay at one place of the window while zooming.
  const zoomAnchor = useRef<{ spot: number[]; clientX: number; clientY: number } | null>(null);

  useEffect(() => {
    if (!clearWanted || clearImage) return;
    const request = new AbortController();
    setClearProblem(null);
    fetch(`${api}/api/clear-view?id=${encodeURIComponent(frame.id)}`, { signal: request.signal }).then(async (response) => {
      if (!response.ok) throw new Error(((await response.json()) as { error?: string }).error);
      const picture = URL.createObjectURL(await response.blob());
      if (request.signal.aborted) URL.revokeObjectURL(picture); else setClearImage(picture);
    }).catch((failure: unknown) => { if (!request.signal.aborted) setClearProblem(failure instanceof Error ? failure.message : String(failure)); });
    return () => request.abort();
  }, [clearWanted, clearImage]);
  useEffect(() => () => { if (clearImage) URL.revokeObjectURL(clearImage); }, [clearImage]);

  function toggleClear(on: boolean) {
    setClearWanted(on);
    setClearProblem(null);
    try { window.localStorage.setItem(CLEAR_VIEW_KEY, on ? 'on' : 'off'); } catch { /* not remembered */ }
  }

  useEffect(() => {
    const stage = stageRef.current;
    if (!stage) return;
    const observer = new ResizeObserver(() => setStageSize({ width: stage.offsetWidth - 2 * STAGE_MARGIN, height: stage.offsetHeight - 2 * STAGE_MARGIN }));
    observer.observe(stage);
    // React attaches wheel listeners as passive; zooming has to stop the page zoom of the browser.
    const wheel = (event: WheelEvent) => {
      if (!event.ctrlKey && !event.metaKey) return;
      event.preventDefault();
      keepInPlace(event.clientX, event.clientY);
      setZoom((current) => clampZoom(current * Math.exp(-event.deltaY * 0.01)));
    };
    stage.addEventListener('wheel', wheel, { passive: false });
    return () => { observer.disconnect(); stage.removeEventListener('wheel', wheel); };
  }, []);

  useLayoutEffect(() => {
    const anchor = zoomAnchor.current;
    const box = imageRef.current?.getBoundingClientRect();
    zoomAnchor.current = null;
    if (!anchor || !box || !stageRef.current) return;
    stageRef.current.scrollLeft += box.left + anchor.spot[0] * box.width - anchor.clientX;
    stageRef.current.scrollTop += box.top + anchor.spot[1] * box.height - anchor.clientY;
  }, [zoom]);

  function keepInPlace(clientX: number, clientY: number) {
    const box = imageRef.current?.getBoundingClientRect();
    if (box?.width && box.height) zoomAnchor.current = { spot: [(clientX - box.left) / box.width, (clientY - box.top) / box.height], clientX, clientY };
  }

  function stepZoom(steps: number) {
    const stage = stageRef.current?.getBoundingClientRect();
    if (stage) keepInPlace(stage.left + stage.width / 2, stage.top + stage.height / 2);
    setZoom((current) => steppedZoom(current, steps));
  }

  const count = corners.length;
  const crosses = count >= 4 && outlineCrosses(corners);
  const canSave = count >= 4 && !crosses && !saving;

  function fractionFrom(event: { clientX: number; clientY: number }): number[] | null {
    const box = imageRef.current?.getBoundingClientRect();
    if (!box || box.width <= 0 || box.height <= 0) return null;
    // Clicks just outside the image (the catcher around it) or within a few pixels of its
    // edge land exactly on the edge - that is where a field leaving the frame is marked.
    const snap = (offset: number, size: number) => offset < EDGE_SNAP_PX ? 0 : offset > size - EDGE_SNAP_PX ? 1 : offset / size;
    return [snap(event.clientX - box.left, box.width), snap(event.clientY - box.top, box.height)];
  }

  function addPoint(event: React.MouseEvent<HTMLDivElement>) {
    if (hiding || count >= MAX_POINTS) return;
    const point = fractionFrom(event);
    if (!point) return;
    firstClicked.current = null;
    // The second click of a double-click lands on the same spot: one point is enough.
    setCorners((current) => event.detail > 1 ? current : [...current, point]);
  }

  function startDrag(event: React.PointerEvent<HTMLSpanElement>, index: number) {
    event.stopPropagation();
    dragIndex.current = index;
    event.currentTarget.setPointerCapture(event.pointerId);
  }

  /** Pulling the small dot in the middle of an edge puts a new point there. */
  function startInsert(event: React.PointerEvent<HTMLSpanElement>, index: number) {
    const point = fractionFrom(event);
    if (point) { setCorners((current) => [...current.slice(0, index), point, ...current.slice(index)]); startDrag(event, index); }
  }

  function removePoint(index: number) {
    setCorners((current) => current.filter((_, position) => position !== index));
  }

  function keyOnPoint(event: React.KeyboardEvent<HTMLSpanElement>, index: number) {
    const step = KEY_STEPS[event.key];
    const box = imageRef.current?.getBoundingClientRect();
    if (event.key === 'Delete' || event.key === 'Backspace') { event.preventDefault(); removePoint(index); }
    if (!step || !box) return;
    event.preventDefault();
    const pixels = event.shiftKey ? 10 : 1;
    setCorners((current) => current.map((entry, position) => position === index ? [within(entry[0] + step[0] * pixels / box.width), within(entry[1] + step[1] * pixels / box.height)] : entry));
  }

  function moveDrag(event: React.PointerEvent<HTMLSpanElement>) {
    const index = dragIndex.current;
    const point = fractionFrom(event);
    if (index == null || !point || !event.buttons) return;
    setCorners((current) => current.map((entry, position) => position === index ? point : entry));
  }

  function startHide(event: React.PointerEvent<HTMLDivElement>) {
    if (!hiding) return;
    const point = fractionFrom(event);
    if (!point) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    setDraft([point[0], point[1], point[0], point[1]]);
  }

  function moveHide(event: React.PointerEvent<HTMLDivElement>) {
    const point = fractionFrom(event);
    if (draft && point) setDraft([draft[0], draft[1], point[0], point[1]]);
  }

  function endHide() {
    if (draft && Math.abs(draft[2] - draft[0]) >= MIN_HIDE && Math.abs(draft[3] - draft[1]) >= MIN_HIDE) {
      setHidden((current) => [...current, [Math.min(draft[0], draft[2]), Math.min(draft[1], draft[3]), Math.max(draft[0], draft[2]), Math.max(draft[1], draft[3])]]);
    }
    setDraft(null);
  }

  async function findAutomatically() {
    setFinding(true);
    setError(null);
    try {
      const response = await fetch(`${api}/api/field-detect`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ frameId: frame.id, ignore: hidden, clearView: clearShown, language }) });
      const result = (await response.json()) as { error?: string; corners?: number[][] };
      if (!response.ok || !result.corners) throw new Error(result.error || 'Local worker failed');
      setCorners(result.corners);
      setFound(result.corners.length);
      setHiding(false);
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : String(failure));
    } finally {
      setFinding(false);
    }
  }

  async function save() {
    if (!canSave) return;
    setSaving(true);
    setError(null);
    try {
      await onSave({ corners }, applyToAll);
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : String(failure));
      setSaving(false);
    }
  }

  async function remove() {
    // Two clicks instead of a browser confirm(): the first arms the button, the second deletes.
    if (!confirmRemove) { setConfirmRemove(true); return; }
    setSaving(true);
    setError(null);
    try {
      await onRemove(applyToAll);
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : String(failure));
      setSaving(false);
      setConfirmRemove(false);
    }
  }

  const points = corners.map(([x, y]) => `${x},${y}`).join(' ');
  const statusText = count < 4 ? t.pointPrompt(count + 1) : crosses ? `⚠ ${t.crossing}` : `✓ ${t.pointCount(count)}`;

  const imageWidth = imageSize.width * fitScale(stageSize, imageSize) * zoom;
  const endDrag = () => { dragIndex.current = null; };

  return <section className="field-workspace" role="dialog" aria-modal="true" aria-labelledby="field-editor-title">
    <header className="field-workspace-bar">
      <div className="field-workspace-title">
        <h2 id="field-editor-title">{existing ? t.fieldEdit : t.fieldSet}</h2>
        <p data-hint={t.fieldPerVideo}>{t.fieldVideo(frame.videoName)}</p>
      </div>
      <label className="cuda-toggle" data-hint={t.clearViewHint}><input type="checkbox" checked={clearWanted} onChange={(event) => toggleClear(event.target.checked)} />{t.clearView}</label>
      <button data-hint={t.autoHint} type="button" className="secondary-button" onClick={() => void findAutomatically()} disabled={finding || saving}>{finding ? t.autoFinding : t.autoFind}</button>
      <button data-hint={t.hideHint} type="button" className={`secondary-button${hiding ? ' active' : ''}`} aria-pressed={hiding} onClick={() => setHiding((current) => !current)} disabled={finding}>{hiding ? t.hideDone : t.hideAreas}</button>
      {hidden.length > 0 && <button data-hint={t.hideClear} type="button" className="secondary-button" onClick={() => setHidden([])} disabled={finding}>{t.hideClear} ({hidden.length})</button>}
      <button data-hint={hintText[language].removePoint} type="button" className="secondary-button" onClick={() => setCorners((current) => current.slice(0, -1))} disabled={!count}>{t.removeLast}</button>
      <button data-hint={hintText[language].resetPoints} type="button" className="secondary-button" onClick={() => setCorners([])} disabled={!count}>{t.reset}</button>
      <div className="field-workspace-zoom">
        <button data-hint={t.zoomHint} aria-label={t.zoomOut} type="button" className="secondary-button" onClick={() => stepZoom(-1)} disabled={zoom <= 1}>−</button>
        <output>{zoomLabel(zoom)}</output>
        <button data-hint={t.zoomHint} aria-label={t.zoomIn} type="button" className="secondary-button" onClick={() => stepZoom(1)}>+</button>
      </div>
    </header>
    <div className="field-workspace-stage" ref={stageRef}>
      {imageFailed ? <div className="field-editor-missing">{t.frameMissing}</div> : <div className={`field-editor-image-wrap${hiding ? ' hiding' : ''}`} style={{ width: imageWidth || undefined }} onClick={addPoint} onPointerDown={startHide} onPointerMove={moveHide} onPointerUp={endHide} onPointerCancel={() => setDraft(null)}>
          <span className="field-editor-edge-catcher" aria-hidden="true" />
          <img ref={imageRef} src={clearShown ? clearImage : `${api}/api/frame?id=${encodeURIComponent(frame.id)}&s=${frame.width}x${frame.height}`} alt="" draggable={false} onLoad={(event) => setImageSize({ width: event.currentTarget.naturalWidth, height: event.currentTarget.naturalHeight })} onError={() => { if (clearShown) { setClearImage(null); setClearWanted(false); } else setImageFailed(true); }} />
          <svg viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true">
            {count >= 4 && !crosses && <path className="field-editor-outside" fillRule="evenodd" d={`M0,0H1V1H0Z M${points.replace(/ /g, ' L').replace(/^/, '')}Z`} />}
            {[...hidden, ...(draft ? [[Math.min(draft[0], draft[2]), Math.min(draft[1], draft[3]), Math.max(draft[0], draft[2]), Math.max(draft[1], draft[3])] as Rect] : [])].map(([x0, y0, x1, y1], index) => <rect key={index} className="field-editor-hidden" x={x0} y={y0} width={x1 - x0} height={y1 - y0} vectorEffect="non-scaling-stroke" />)}
            {count >= 2 && (count >= 4
              ? <polygon points={points} className={`field-editor-shape closed${crosses ? ' crossing' : ''}`} vectorEffect="non-scaling-stroke" />
              : <polyline points={points} className="field-editor-shape" vectorEffect="non-scaling-stroke" />)}
          </svg>
          {!hiding && count >= 4 && count < MAX_POINTS && corners.map(([x, y], index) => {
            const next = corners[(index + 1) % count];
            return <span key={`edge-${index}`} className="field-editor-middle" aria-hidden="true" style={{ left: `${(x + next[0]) * 50}%`, top: `${(y + next[1]) * 50}%` }} onClick={(event) => event.stopPropagation()} onPointerDown={(event) => startInsert(event, index + 1)} onPointerMove={moveDrag} onPointerUp={endDrag} onPointerCancel={endDrag} />;
          })}
          {corners.map(([x, y], index) => <span
            key={index}
            className="field-editor-dot"
            role="button"
            tabIndex={0}
            aria-label={t.pointLabel(index + 1)}
            style={{ left: `${x * 100}%`, top: `${y * 100}%` }}
            onClick={(event) => { event.stopPropagation(); if (event.detail === 1) firstClicked.current = index; }}
            onDoubleClick={() => { if (firstClicked.current === index) removePoint(index); }}
            onKeyDown={(event) => keyOnPoint(event, index)}
            onPointerDown={(event) => startDrag(event, index)}
            onPointerMove={moveDrag}
            onPointerUp={endDrag}
            onPointerCancel={endDrag}
          ><b>{index + 1}</b></span>)}
        </div>}
    </div>
    <footer className="field-workspace-bar">
      <div className="field-workspace-title">
        <strong className={count < 4 || crosses ? 'field-editor-status' : 'field-editor-status done'} role="status">{statusText}</strong>
        <p>{hiding ? t.hideHint : found !== null ? t.autoDone(found) : t.editorIntro}</p>
        {clearWanted && !clearImage && <p role="status">{clearProblem ? `${t.clearView}: ${clearProblem}` : t.clearViewWait}</p>}
        {error && <div className="benchmark-error" role="alert">{error}</div>}
      </div>
      {videoCount > 1 && <label className="cuda-toggle" data-hint={t.fieldPerVideo}><input type="checkbox" checked={applyToAll} onChange={(event) => setApplyToAll(event.target.checked)} />{t.fieldApplyAll(videoCount)}</label>}
      {existing && <button data-hint={hintText[language].removeField} type="button" className={`secondary-button field-editor-remove${confirmRemove ? ' armed' : ''}`} onClick={() => void remove()} onBlur={() => setConfirmRemove(false)} disabled={saving}>{confirmRemove ? t.fieldRemoveConfirm : t.fieldRemove}</button>}
      <button data-hint={hintText[language].cancel} type="button" className="secondary-button" onClick={onCancel}>{t.cancel}</button>
      <button data-hint={hintText[language].saveField} type="button" className="primary-button" onClick={() => void save()} disabled={!canSave}>{t.save}</button>
    </footer>
  </section>;
}
