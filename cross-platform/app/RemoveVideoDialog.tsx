import { useState } from 'react';
import type { Language } from './useTrainer';

const text = {
  de: {
    title: (name: string) => `„${name}“ aus dem Projekt entfernen?`, loss: (images: number, labelled: number) => `Bilder, die aus dem Projekt gehen: ${images}. Davon mit Labels: ${labelled}.`,
    keep: 'Die Videodatei bleibt, wo sie ist. Fertige Modelle bleiben auch. Direkt danach kannst du das Entfernen rückgängig machen, solange die App offen ist.', test: 'Die Bilder gehören zum unabhängigen Test. Die Vergleichswerte der Modelle musst du danach neu berechnen.',
    cancel: 'Abbrechen', cancelHint: 'Nichts entfernen.', run: 'Entfernen', runHint: 'Die Bilder dieses Videos aus dem Projekt nehmen.',
  },
  en: {
    title: (name: string) => `Remove “${name}” from the project?`, loss: (images: number, labelled: number) => `Images leaving the project: ${images}. With labels: ${labelled}.`,
    keep: 'The video file stays where it is. Finished models stay too. Right afterwards you can undo this, as long as the app is open.', test: 'The images belong to the independent test. The comparison values of the models have to be calculated again afterwards.',
    cancel: 'Cancel', cancelHint: 'Remove nothing.', run: 'Remove', runHint: 'Take the images of this video out of the project.',
  },
  es: {
    title: (name: string) => `¿Quitar «${name}» del proyecto?`, loss: (images: number, labelled: number) => `Imágenes que salen del proyecto: ${images}. Con etiquetas: ${labelled}.`,
    keep: 'El archivo de vídeo se queda donde está. Los modelos terminados también. Justo después puedes deshacerlo, mientras la app esté abierta.', test: 'Las imágenes pertenecen a la prueba independiente. Después hay que volver a calcular los valores de comparación de los modelos.',
    cancel: 'Cancelar', cancelHint: 'No quitar nada.', run: 'Quitar', runHint: 'Sacar del proyecto las imágenes de este vídeo.',
  },
  fr: {
    title: (name: string) => `Retirer « ${name} » du projet ?`, loss: (images: number, labelled: number) => `Images retirées du projet : ${images}. Annotées : ${labelled}.`,
    keep: 'Le fichier vidéo reste où il est. Les modèles terminés aussi. Juste après, tu peux annuler, tant que l’app est ouverte.', test: 'Ces images font partie du test indépendant. Il faudra recalculer les valeurs de comparaison des modèles.',
    cancel: 'Annuler', cancelHint: 'Ne rien retirer.', run: 'Retirer', runHint: 'Sortir les images de cette vidéo du projet.',
  },
} satisfies Record<Language, unknown>;

/** Says what is lost before a video leaves the project. */
export default function RemoveVideoDialog({ name, images, labelled, test, language, onCancel, onRemove }: {
  name: string; images: number; labelled: number; test: boolean; language: Language; onCancel: () => void; onRemove: () => Promise<void>;
}) {
  const s = text[language];
  const [waiting, setWaiting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  async function submit() {
    setWaiting(true);
    setError(null);
    try { await onRemove(); }
    catch (failure) { setError(failure instanceof Error ? failure.message : String(failure)); setWaiting(false); }
  }
  return <div className="walkthrough-backdrop" role="presentation">
    <form className="onnx-dialog remove-video" role="alertdialog" aria-modal="true" aria-labelledby="remove-video-title" onKeyDown={(event) => { if (event.key === 'Escape') onCancel(); }} onSubmit={(event) => { event.preventDefault(); void submit(); }}>
      <h2 id="remove-video-title">{s.title(name)}</h2>
      <p><strong>{s.loss(images, labelled)}</strong></p>
      <p>{s.keep}</p>
      {test && <p>{s.test}</p>}
      {error && <div className="benchmark-error" role="alert">{error}</div>}
      <div className="onnx-actions">
        <button autoFocus data-hint={s.cancelHint} type="button" className="secondary-button" onClick={onCancel}>{s.cancel}</button>
        <button data-hint={s.runHint} type="submit" className="primary-button danger" disabled={waiting}>{s.run}</button>
      </div>
    </form>
  </div>;
}
