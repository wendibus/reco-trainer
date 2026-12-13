import { useState } from 'react';
import ClassShape from './ClassShape';
import { categoryColor, type Language } from './useTrainer';

export interface ImportClassesInfo {
  kind: 'onnx' | 'dataset'; fileName: string; categories: string[];
  classes: { name: string; suggested: string | null; count?: number }[];
  inputSize?: number | null; license?: string; candidates?: boolean; includeUnlabelled?: boolean;
}

/** Nothing to ask when every class already has one of our names. */
export function namesMatch(info: ImportClassesInfo) {
  return info.classes.every((item) => item.suggested === item.name.trim().toLowerCase());
}

const IGNORED = '-';
const text = {
  de: {
    title: 'Was ist was?', intro: (file: string) => `„${file}“ benennt die Dinge vielleicht anders als wir. Prüfe, was zusammengehört.`,
    theirs: 'Im Import', ours: 'Bei uns', leave: 'Nicht übernehmen', boxes: (count: number) => `Boxen: ${count}`, unnamed: (index: number) => `Klasse ${index}`,
    noNames: 'In dieser Datei stehen keine Namen. Lege fest, was die Klassen bedeuten. Die Reihenfolge steht beim Anbieter des Modells, die Zählung beginnt bei 0.',
    more: (count: number) => `${count} weitere werden nicht übernommen`, add: 'Weitere Klasse', addHint: 'Eine Klasse mehr anlegen, falls das Modell noch mehr kennt.',
    missing: (names: string) => `Dieses Modell erkennt nicht: ${names}.`, name: 'Name in deiner Liste', details: 'Weitere Angaben', size: 'Eingabegröße (px)', sizeHint: 'Nur nötig, wenn das Modell keine feste quadratische Eingabe hat.', license: 'Lizenz (freiwillig)',
    cancel: 'Abbrechen', cancelHint: 'Schließen, ohne etwas zu importieren.', run: 'Importieren', runHint: 'Mit dieser Zuordnung importieren.', nothing: 'Ordne mindestens eine Klasse zu.',
  },
  en: {
    title: 'What is what?', intro: (file: string) => `“${file}” may use other names than we do. Check what belongs together.`,
    theirs: 'In the import', ours: 'Here', leave: 'Leave out', boxes: (count: number) => `Boxes: ${count}`, unnamed: (index: number) => `Class ${index}`,
    noNames: 'This file contains no names. Set what its classes mean. The provider of the model tells the order, counting starts at 0.',
    more: (count: number) => `${count} more are left out`, add: 'Another class', addHint: 'Add one more class if the model knows more.',
    missing: (names: string) => `This model does not detect: ${names}.`, name: 'Name in your list', details: 'More details', size: 'Input size (px)', sizeHint: 'Only needed when the model has no fixed square input.', license: 'License (optional)',
    cancel: 'Cancel', cancelHint: 'Close without importing anything.', run: 'Import', runHint: 'Import with these classes.', nothing: 'Match at least one class.',
  },
  es: {
    title: '¿Qué es qué?', intro: (file: string) => `«${file}» puede usar otros nombres. Comprueba qué corresponde a qué.`,
    theirs: 'En la importación', ours: 'Aquí', leave: 'No importar', boxes: (count: number) => `Cuadros: ${count}`, unnamed: (index: number) => `Clase ${index}`,
    noNames: 'Este archivo no contiene nombres. Indica qué significan sus clases. El proveedor del modelo indica el orden; se cuenta desde 0.',
    more: (count: number) => `${count} más no se importan`, add: 'Otra clase', addHint: 'Añade una clase más si el modelo conoce más.',
    missing: (names: string) => `Este modelo no detecta: ${names}.`, name: 'Nombre en tu lista', details: 'Más datos', size: 'Tamaño de entrada (px)', sizeHint: 'Solo es necesario si el modelo no tiene una entrada cuadrada fija.', license: 'Licencia (opcional)',
    cancel: 'Cancelar', cancelHint: 'Cerrar sin importar nada.', run: 'Importar', runHint: 'Importar con esta asignación.', nothing: 'Asigna al menos una clase.',
  },
  fr: {
    title: 'Qui est quoi ?', intro: (file: string) => `« ${file} » utilise peut-être d’autres noms. Vérifie ce qui va ensemble.`,
    theirs: 'Dans l’import', ours: 'Chez nous', leave: 'Ne pas importer', boxes: (count: number) => `Boîtes : ${count}`, unnamed: (index: number) => `Classe ${index}`,
    noNames: 'Ce fichier ne contient aucun nom. Indique ce que signifient ses classes. Le fournisseur du modèle donne l’ordre ; on compte à partir de 0.',
    more: (count: number) => `${count} autres ne sont pas importées`, add: 'Autre classe', addHint: 'Ajouter une classe si le modèle en connaît d’autres.',
    missing: (names: string) => `Ce modèle ne détecte pas : ${names}.`, name: 'Nom dans ta liste', details: 'Autres informations', size: 'Taille d’entrée (px)', sizeHint: 'Nécessaire uniquement si le modèle n’a pas d’entrée carrée fixe.', license: 'Licence (facultatif)',
    cancel: 'Annuler', cancelHint: 'Fermer sans rien importer.', run: 'Importer', runHint: 'Importer avec cette correspondance.', nothing: 'Associe au moins une classe.',
  },
} satisfies Record<Language, unknown>;

/** Which of our classes is what in a foreign model or dataset. Only shown while importing. */
export default function ImportClassesDialog({ info, language, categoryName, onCancel, onImport }: {
  info: ImportClassesInfo; language: Language; categoryName: (name: string) => string;
  onCancel: () => void; onImport: (path: string, payload: Record<string, unknown>) => void;
}) {
  const s = text[language];
  const model = info.kind === 'onnx';
  const unnamed = model && info.classes.length === 0;
  const [choices, setChoices] = useState<string[]>(() => unnamed ? [IGNORED] : info.classes.map((item) => item.suggested ?? IGNORED));
  const [name, setName] = useState(info.fileName.replace(/\.onnx$/i, ''));
  const [inputSize, setInputSize] = useState(info.inputSize ?? 640);
  const [license, setLicense] = useState(info.license ?? '');
  const rows = choices.map((choice, index) => ({ index, choice, name: info.classes[index]?.name || s.unnamed(index), count: info.classes[index]?.count }));
  // Models trained on everyday photos know 80 things: show the fitting ones, fold up the rest.
  const folds = (index: number) => info.classes.length > 12 && !info.classes[index].suggested;
  const missing = info.categories.filter((category) => !choices.includes(category));
  const ready = choices.some((choice) => choice !== IGNORED);

  const row = ({ index, choice, name: theirs, count }: typeof rows[number]) => <li key={index} className={choice === IGNORED ? 'left-out' : ''}>
    <span>{theirs}{count != null && <small>{s.boxes(count)}</small>}</span>
    <i aria-hidden="true">{choice !== IGNORED && <ClassShape name={choice} color={categoryColor(choice)} />}</i>
    <select aria-label={theirs} value={choice} onChange={(event) => setChoices((current) => current.map((item, position) => position === index ? event.target.value : item))}>
      {info.categories.map((category) => <option key={category} value={category}>{categoryName(category)}</option>)}
      <option value={IGNORED}>{s.leave}</option>
    </select>
  </li>;
  function submit() {
    if (model) onImport('/api/import-onnx', { chosen: true, name, inputSize, license, classNames: choices.join(',') });
    else onImport('/api/import-labels', { chosen: true, candidates: Boolean(info.candidates), includeUnlabelled: Boolean(info.includeUnlabelled), classChoice: Object.fromEntries(info.classes.map((item, index) => [item.name, choices[index] === IGNORED ? '' : choices[index]])) });
  }
  const folded = rows.filter(({ index }) => folds(index));

  return <div className="walkthrough-backdrop" role="presentation">
    <form className="onnx-dialog import-classes" role="dialog" aria-modal="true" aria-labelledby="import-classes-title" onKeyDown={(event) => { if (event.key === 'Escape') onCancel(); }} onSubmit={(event) => { event.preventDefault(); submit(); }}>
      <h2 id="import-classes-title">{s.title}</h2>
      <p>{unnamed ? s.noNames : s.intro(info.fileName)}</p>
      <div className="import-classes-list">
        <div className="import-classes-head" aria-hidden="true"><span>{s.theirs}</span><span>{s.ours}</span></div>
        <ul>{rows.filter(({ index }) => !folds(index)).map(row)}</ul>
        {folded.length > 0 && <details><summary>{s.more(folded.filter(({ choice }) => choice === IGNORED).length)}</summary><ul>{folded.map(row)}</ul></details>}
        {unnamed && <button data-hint={s.addHint} type="button" className="secondary-button" onClick={() => setChoices((current) => [...current, IGNORED])}>{s.add}</button>}
      </div>
      {!ready ? <small role="status">{s.nothing}</small> : model && missing.length > 0 && <small role="status">{s.missing(missing.map(categoryName).join(', '))}</small>}
      {model && <label>{s.name}<input value={name} maxLength={120} onChange={(event) => setName(event.target.value)} /></label>}
      {model && <details><summary>{s.details}</summary>
        <label>{s.size}<input type="number" min={64} max={4096} value={inputSize} onChange={(event) => setInputSize(Number(event.target.value))} /><small>{s.sizeHint}</small></label>
        <label>{s.license}<input value={license} maxLength={300} onChange={(event) => setLicense(event.target.value)} /></label>
      </details>}
      <div className="onnx-actions"><button data-hint={s.cancelHint} type="button" className="secondary-button" onClick={onCancel}>{s.cancel}</button><button data-hint={s.runHint} type="submit" className="primary-button" disabled={!ready}>{s.run}</button></div>
    </form>
  </div>;
}
