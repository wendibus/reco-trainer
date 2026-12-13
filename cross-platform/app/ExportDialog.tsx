import { useState } from 'react';
import type { Job } from './JobDialog';
import { hintText } from './hints';

type Language = 'de' | 'en' | 'es' | 'fr';
export type RegistryModel = { id: string; name: string; purpose?: string; license: string; licenseUrl?: string; source?: string; installed?: boolean | null };
export type ExportOptions = { formats: Array<'yolo' | 'coco'>; anonymize: false; zip: boolean };

const text: Record<Language, {
  title: string; purpose: string; share: string; shareHint: string; own: string; ownHint: string; format: string; both: string; zip: string; models: string; next: string; start: string; cancel: string;
  resultImages: (images: number, boxes: number) => string; resultFolder: string; showFolder: string;
}> = {
  de: {
    title: 'Datensatz exportieren', purpose: 'Wofür?', share: 'Zum Weitergeben, ohne persönliche Daten', shareHint: 'Köpfe, Nummern und Schriften werden unkenntlich, Zuschauer verschwinden. Du siehst jedes Bild an, bevor es in den Datensatz kommt.',
    own: 'Für mich, mit den Originalbildern', ownHint: 'Personen sind erkennbar. Nicht weitergeben, wenn nicht alle zugestimmt haben.',
    format: 'Format', both: 'beide', zip: 'ZIP-Datei erstellen', models: 'Verwendete Modelle und Lizenzen', next: 'Weiter', start: 'Exportieren', cancel: 'Abbrechen',
    resultImages: (images, boxes) => `${images} Bilder, ${boxes} Boxen.`, resultFolder: 'Gespeichert in', showFolder: 'Ordner anzeigen',
  },
  en: {
    title: 'Export dataset', purpose: 'What for?', share: 'For sharing, without personal data', shareHint: 'Heads, numbers and writing become unrecognizable, spectators disappear. You look at every image before it goes into the dataset.',
    own: 'For myself, with the original images', ownHint: 'People are recognizable. Do not share it unless everyone agreed.',
    format: 'Format', both: 'both', zip: 'Create a ZIP file', models: 'Models used and their licenses', next: 'Continue', start: 'Export', cancel: 'Cancel',
    resultImages: (images, boxes) => `${images} images, ${boxes} boxes.`, resultFolder: 'Saved in', showFolder: 'Show folder',
  },
  es: {
    title: 'Exportar conjunto de datos', purpose: '¿Para qué?', share: 'Para compartir, sin datos personales', shareHint: 'Cabezas, números y textos quedan irreconocibles y el público desaparece. Miras cada imagen antes de que entre en el conjunto.',
    own: 'Para mí, con las imágenes originales', ownHint: 'Se reconoce a las personas. No lo compartas si no están todas de acuerdo.',
    format: 'Formato', both: 'ambos', zip: 'Crear un archivo ZIP', models: 'Modelos usados y sus licencias', next: 'Continuar', start: 'Exportar', cancel: 'Cancelar',
    resultImages: (images, boxes) => `${images} imágenes, ${boxes} cuadros.`, resultFolder: 'Guardado en', showFolder: 'Mostrar carpeta',
  },
  fr: {
    title: 'Exporter le jeu de données', purpose: 'Pour quoi faire ?', share: 'Pour partager, sans données personnelles', shareHint: 'Têtes, numéros et textes deviennent méconnaissables, le public disparaît. Tu regardes chaque image avant qu’elle entre dans le jeu de données.',
    own: 'Pour moi, avec les images originales', ownHint: 'Les personnes sont reconnaissables. Ne pas partager sans l’accord de toutes.',
    format: 'Format', both: 'les deux', zip: 'Créer un fichier ZIP', models: 'Modèles utilisés et leurs licences', next: 'Continuer', start: 'Exporter', cancel: 'Annuler',
    resultImages: (images, boxes) => `${images} images, ${boxes} boîtes.`, resultFolder: 'Enregistré dans', showFolder: 'Afficher le dossier',
  },
};

export function ExportDialog({ language, onShare, onStart, onClose }: { language: Language; onShare: () => void; onStart: (options: ExportOptions) => void; onClose: () => void }) {
  const t = text[language];
  const [share, setShare] = useState(true);
  const [options, setOptions] = useState<ExportOptions>({ formats: ['yolo', 'coco'], anonymize: false, zip: true });
  const formatValue = options.formats.length === 2 ? 'both' : options.formats[0];

  return <div className="walkthrough-backdrop" role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget) onClose(); }}>
    <form className="onnx-dialog export-dialog" role="dialog" aria-modal="true" aria-labelledby="export-title" onSubmit={(event) => { event.preventDefault(); if (share) onShare(); else onStart(options); }}>
      <h2 id="export-title">{t.title}</h2>
      <fieldset className="export-purpose" aria-label={t.purpose}>
        <label className="export-toggle"><input type="radio" name="purpose" checked={share} onChange={() => setShare(true)} /><span><strong>{t.share}</strong><small>{t.shareHint}</small></span></label>
        <label className="export-toggle"><input type="radio" name="purpose" checked={!share} onChange={() => setShare(false)} /><span><strong>{t.own}</strong><small>{t.ownHint}</small></span></label>
      </fieldset>
      {!share && <><fieldset className="export-choice"><legend>{t.format}</legend>
        {(['yolo', 'coco', 'both'] as const).map((value) => <label key={value}><input type="radio" name="format" checked={formatValue === value} onChange={() => setOptions((now) => ({ ...now, formats: value === 'both' ? ['yolo', 'coco'] : [value] }))} />{value === 'both' ? t.both : value.toUpperCase()}</label>)}
      </fieldset>
      <label className="export-toggle"><input type="checkbox" checked={options.zip} onChange={(event) => setOptions((now) => ({ ...now, zip: event.target.checked }))} /><span>{t.zip}</span></label></>}
      <div className="onnx-actions"><button data-hint={hintText[language].cancel} type="button" className="secondary-button" onClick={onClose}>{t.cancel}</button><button data-hint={share ? t.shareHint : hintText[language].startExport} type="submit" className="primary-button">{share ? t.next : t.start}</button></div>
    </form>
  </div>;
}

/** Result part of the job window after a dataset export. */
export function ExportResult({ job, language, onReveal }: { job: Job; language: Language; onReveal: (exportName: string) => void }) {
  const t = text[language];
  const result = job.result as { kind?: string; name?: string; folder?: string; zip?: string | null; images?: number; annotations?: number; models?: RegistryModel[] } | null | undefined;
  if (!result || result.kind !== 'dataset-export') return null;
  return <div className="export-result">
    <p>{t.resultImages(result.images ?? 0, result.annotations ?? 0)}</p>
    <p className="export-path"><span>{t.resultFolder}</span><code>{result.zip ?? result.folder}</code></p>
    {result.name && <button data-hint={hintText[language].showFolder} type="button" className="secondary-button" onClick={() => onReveal(result.name!)}>{t.showFolder}</button>}
    {result.models && result.models.length > 0 && <details className="export-models"><summary>{t.models}</summary><ul>{result.models.map((model) => <li key={model.id}>{model.name} · {model.license}</li>)}</ul></details>}
  </div>;
}
