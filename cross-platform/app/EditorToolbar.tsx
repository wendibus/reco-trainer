import { categoryColor, type Trainer } from './useTrainer';

/** Tools, class and undo for the selected picture. */
export default function EditorToolbar({ trainer }: { trainer: Trainer }) {
  const {
    acceptAutomatic, acceptThenNext, toggleAcceptThenNext, autoOnFrame, categories, category, categoryName, changeCategory, et, future, h, history,
    mode, redo, rejectAutomatic, removeSelected, selectedAnnotation, selectedFrame, setMode, setSelectedAnnotationID, spaceHeld,
    spaceKey, t, toolMode, undo,
  } = trainer;

  // How many boxes of each class the shown picture has, in the order of the class list.
  const counts = new Map<string, number>();
  for (const box of selectedFrame?.annotations ?? []) counts.set(box.category, (counts.get(box.category) ?? 0) + 1);
  const shown = [...new Set<string>([...categories, ...counts.keys()])].filter((item) => counts.has(item));

  return <div className="annotation-toolbar"><div className="tool-group"><button data-hint={h.select} type="button" className={mode === 'select' ? 'active' : ''} onClick={() => setMode('select')}>⌖ {t.select}</button><button data-hint={h.draw} type="button" className={mode === 'draw' ? (spaceHeld ? 'active resting' : 'active') : ''} onClick={() => { setSelectedAnnotationID(null); setMode('draw'); }}>＋ {t.draw} <kbd>B</kbd></button><button data-hint={h.pan} type="button" className={toolMode === 'pan' ? 'active' : ''} onClick={() => setMode('pan')}>↔ {t.pan} <kbd>{spaceKey}</kbd></button></div><label htmlFor="category">{selectedAnnotation ? et.selectedClass : t.annotate}</label><span className="category-swatch" style={{ background: categoryColor(selectedAnnotation?.category ?? category) }} aria-hidden="true" /><select id="category" data-hint={et.changeClass} value={selectedAnnotation?.category ?? category} onChange={(event) => void changeCategory(event.target.value)}>{categories.map((item, index) => <option value={item} key={item}>{index < 9 ? `${categoryName(item)} (${index + 1})` : categoryName(item)}</option>)}</select><ul className="class-counts">{shown.map((item) => <li key={item}><span style={{ background: categoryColor(item) }} aria-hidden="true" />{categoryName(item)} <b>{counts.get(item)}</b></li>)}</ul><div className="edit-actions"><button data-hint={h.undo} type="button" onClick={() => void undo()} disabled={!history.length} aria-label={t.undo}>↶</button><button data-hint={h.redo} type="button" onClick={() => void redo()} disabled={!future.length} aria-label={t.redo}>↷</button><button data-hint={h.removeBox} type="button" onClick={() => void removeSelected()} disabled={!selectedAnnotation}>{t.remove}</button>{autoOnFrame > 0 && <><span className="accept-group"><button data-hint={h.accept} type="button" className="accept" onClick={() => void acceptAutomatic()}>{t.accept} <kbd>A</kbd></button><button data-hint={t.acceptNext} aria-label={t.acceptNext} aria-pressed={acceptThenNext} type="button" className={acceptThenNext ? 'accept-next on' : 'accept-next'} onClick={() => toggleAcceptThenNext(!acceptThenNext)}>→</button></span><button data-hint={h.reject} type="button" className="reject" onClick={() => void rejectAutomatic()}>{t.reject}</button></>}</div></div>;
}
