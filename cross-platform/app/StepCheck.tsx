import { useEffect, useState } from 'react';
import ClassShape from './ClassShape';
import EditorControls from './EditorControls';
import EditorToolbar from './EditorToolbar';
import FrameList from './FrameList';
import FrameStage from './FrameStage';
import ReviewBars from './ReviewBars';
import { stepText } from './stepText';
import type { StepProps } from './StepsView';
import { categoryColor, type LocalAnnotation } from './useTrainer';

/** Automatic boxes below this confidence are asked about one by one. */
const UNSURE_BELOW = 0.5;
export const isUnsure = (box: LocalAnnotation) => box.source === 'auto' && (box.confidence ?? 0) < UNSURE_BELOW;

/** Step 3: first the uncertain boxes one by one, then every picture with the full editor. */
export default function StepCheck({ trainer, go }: StepProps) {
  const {
    adoptAllCandidates, adoptableCandidates, api, categories, categoryName, frames, framesReady, isWorking, language, saveFrameBoxes,
    selectedAnnotationID, selectedFrame, setEditorKeys, setMode, setSelectedAnnotationID, setSelectedFrameID, chooseFrame,
  } = trainer;
  const s = stepText[language];
  // The model comparison sends people here with a test image selected; those are reviewed in the full editor.
  const [all, setAll] = useState(Boolean(selectedFrame?.heldOut && selectedFrame.reviewStatus === 'candidate'));
  const [saving, setSaving] = useState(false);
  const [undo, setUndo] = useState<{ frameID: string; boxes: LocalAnnotation[] }[]>([]);

  const automatic = frames.flatMap((frame) => frame.annotations.filter((box) => box.source === 'auto').map((box) => ({ frame, box })));
  const queue = automatic.filter(({ box }) => isUnsure(box)).sort((a, b) => (a.box.confidence ?? 0) - (b.box.confidence ?? 0));
  const item = queue[0];
  const asking = !all && Boolean(item);

  // The editor's own shortcuts only work where every picture can be edited.
  useEffect(() => { setEditorKeys(all); return () => setEditorKeys(false); }, [all]);
  useEffect(() => { if (asking) { chooseFrame(item.frame.id); setMode('select'); } }, [asking, item?.frame.id]);
  useEffect(() => {
    if (!asking || selectedFrame?.id !== item.frame.id || selectedAnnotationID === item.box.id) return;
    // After the editor has reset its selection for the new picture.
    const timer = window.setTimeout(() => setSelectedAnnotationID(item.box.id), 0);
    return () => window.clearTimeout(timer);
  });

  /** A class keeps the box under that name, null removes it. */
  async function answer(name: string | null) {
    if (!item || saving) return;
    setSaving(true);
    // A clicked answer must not keep the focus: Enter always confirms the next question.
    (document.activeElement as HTMLElement | null)?.blur();
    const before = item.frame.annotations.map((box) => ({ ...box }));
    const next = name === null ? before.filter((box) => box.id !== item.box.id)
      : before.map((box) => box.id === item.box.id ? { ...box, category: name, source: 'manual', confidence: name === box.category ? box.confidence : null } : box);
    if (await saveFrameBoxes(item.frame.id, next)) setUndo((items) => [...items, { frameID: item.frame.id, boxes: before }].slice(-30));
    setSaving(false);
  }
  /** Everything the program is sure about counts as checked from now on. */
  async function acceptClear() {
    if (saving) return;
    setSaving(true);
    for (const frame of frames) {
      if (!frame.annotations.some((box) => box.source === 'auto')) continue;
      if (!await saveFrameBoxes(frame.id, frame.annotations.map((box) => box.source === 'auto' ? { ...box, source: 'manual' } : box))) break;
    }
    setUndo([]);
    setSaving(false);
  }
  async function takeBack() {
    const last = undo[undo.length - 1];
    if (!last || saving) return;
    setSaving(true);
    if (await saveFrameBoxes(last.frameID, last.boxes)) { setUndo((items) => items.slice(0, -1)); setSelectedFrameID(last.frameID); }
    setSaving(false);
  }

  useEffect(() => {
    if (all) return;
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target?.closest('input, select, textarea, [role="dialog"], dialog, .steps-menus')) return;
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'z') { event.preventDefault(); void takeBack(); return; }
      if (!item || event.metaKey || event.ctrlKey || event.altKey || event.repeat) return;
      if (event.key === 'Enter' && !target?.closest('.steps-question button')) { event.preventDefault(); void answer(item.box.category); }
      else if (event.key === '0') void answer(null);
      else if (categories[Number(event.key) - 1]) void answer(categories[Number(event.key) - 1]);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

  if (!framesReady) return <div className="steps-empty"><h2>{s.noLabels}</h2><div className="steps-actions"><button data-hint={s.steps[0]} type="button" className="primary-button" onClick={() => go(0)}>{s.steps[0]}</button></div></div>;

  const tabs = <div className="segmented steps-tabs" role="group">
    <button data-hint={s.unsure} type="button" className={all ? '' : 'active'} aria-pressed={!all} onClick={() => setAll(false)}>{s.unsure}{queue.length > 0 && ` (${queue.length})`}</button>
    <button data-hint={s.all} type="button" className={all ? 'active' : ''} aria-pressed={all} onClick={() => setAll(true)}>{s.all} ({frames.length})</button>
  </div>;

  if (all) return <div className="steps-editor">
    <aside className="steps-list">{tabs}<FrameList trainer={trainer} /></aside>
    <section className="steps-work"><EditorToolbar trainer={trainer} /><div className="editor-shell video-ready"><FrameStage trainer={trainer} /><EditorControls trainer={trainer} /></div><ReviewBars trainer={trainer} /></section>
  </div>;

  if (!item) return <div className="steps-empty">{tabs}
    <h2>{s.checked}</h2><p>{s.checkedHint(automatic.length)}</p>
    {adoptableCandidates.length > 0 && <p>{s.adoptHint}</p>}
    <div className="steps-actions">
      {undo.length > 0 && <button data-hint={s.undo} type="button" className="secondary-button" onClick={() => void takeBack()} disabled={saving}>{s.undo}</button>}
      {adoptableCandidates.length > 0 && <button data-hint={s.adoptHint} type="button" className="primary-button" onClick={() => void adoptAllCandidates()} disabled={isWorking}>{s.adopt(adoptableCandidates.length)}</button>}
      {automatic.length > 0 && <button data-hint={s.acceptClearHint} type="button" className="secondary-button" onClick={() => void acceptClear()} disabled={saving || isWorking}>{s.acceptClear(automatic.length)}</button>}
      <button data-hint={s.toTrain} type="button" className={adoptableCandidates.length ? 'secondary-button' : 'primary-button'} onClick={() => go(3)}>{s.toTrain}</button>
    </div>
  </div>;

  const { frame, box } = item;
  const radius = Math.max(box.width, box.height) * 0.85;
  return <div className="steps-editor asking">
    <section className="steps-work"><div className="editor-shell"><FrameStage trainer={trainer} /></div></section>
    <aside className="steps-question">{tabs}
      <p aria-live="polite">{s.left(queue.length)}</p>
      <svg className="steps-loupe" viewBox={`${box.x + box.width / 2 - radius} ${box.y + box.height / 2 - radius} ${radius * 2} ${radius * 2}`} aria-hidden="true"><image href={`${api}/api/frame?id=${encodeURIComponent(frame.id)}&s=${frame.width}x${frame.height}`} width={frame.width} height={frame.height} /></svg>
      <div><h2>{s.question(categoryName(box.category))}</h2>{box.confidence != null && <p>{s.confidence(Math.round(box.confidence * 100))}</p>}<p>{s.redraw}</p></div>
      <div className="steps-verdict">
        <button data-hint={s.yes(categoryName(box.category))} type="button" className="primary-button" onClick={() => void answer(box.category)} disabled={saving}>{s.yes(categoryName(box.category))} <kbd>Enter</kbd></button>
        <button data-hint={s.noHint(categoryName(box.category))} type="button" className="secondary-button steps-no" onClick={() => void answer(null)} disabled={saving}>{s.no} <kbd>0</kbd></button>
      </div>
      {categories.some((name) => name !== box.category) && <p className="steps-other">{s.other}</p>}
      <div className="steps-answers">
        {categories.map((name, index) => name === box.category ? null : <button key={name} data-hint={categoryName(name)} type="button" className="secondary-button" onClick={() => void answer(name)} disabled={saving}><ClassShape name={name} color={categoryColor(name)} /><span>{categoryName(name)}</span><kbd>{index + 1}</kbd></button>)}
      </div>
      {undo.length > 0 && <button data-hint={s.undo} type="button" className="steps-link" onClick={() => void takeBack()} disabled={saving}>{s.undo}</button>}
    </aside>
  </div>;
}
