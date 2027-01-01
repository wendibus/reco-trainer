import { useState } from 'react';
import type { Language } from './useTrainer';
import VideoPart, { useVideoPart, type Part } from './VideoPart';

const text = {
  de: {
    title: 'Mehr Bilder holen', intro: (name: string, images: number) => `${images} Bilder aus „${name}“ sind schon im Projekt. Neue kommen dort dazu, wo die größten Lücken sind. Vorhandene Boxen bleiben.`,
    count: 'Neue Bilder', moved: 'Das Video liegt nicht mehr am alten Platz. Zeig mir, wo es jetzt ist.', locate: 'Video suchen', locateHint: 'Die Videodatei auswählen, aus der die Bilder stammen.', cancel: 'Abbrechen', cancelHint: 'Schließen, ohne Bilder zu holen.', run: 'Bilder holen', runHint: 'Die neuen Bilder aus dem Video holen.',
  },
  en: {
    title: 'Get more images', intro: (name: string, images: number) => `${images} images from “${name}” are already in the project. New ones are added where the widest gaps are. Existing boxes stay.`,
    count: 'New images', moved: 'The video is no longer where it was. Show me where it is now.', locate: 'Find video', locateHint: 'Choose the video file the images came from.', cancel: 'Cancel', cancelHint: 'Close without getting images.', run: 'Get images', runHint: 'Take the new images from the video.',
  },
  es: {
    title: 'Obtener más imágenes', intro: (name: string, images: number) => `${images} imágenes de «${name}» ya están en el proyecto. Las nuevas se añaden donde hay más espacio entre ellas. Los cuadros existentes se conservan.`,
    count: 'Imágenes nuevas', moved: 'El vídeo ya no está donde estaba. Indica dónde está ahora.', locate: 'Buscar vídeo', locateHint: 'Elegir el archivo de vídeo del que proceden las imágenes.', cancel: 'Cancelar', cancelHint: 'Cerrar sin obtener imágenes.', run: 'Obtener imágenes', runHint: 'Extraer las imágenes nuevas del vídeo.',
  },
  fr: {
    title: 'Plus d’images', intro: (name: string, images: number) => `${images} images de « ${name} » sont déjà dans le projet. Les nouvelles s’ajoutent là où les écarts sont les plus grands. Les boîtes existantes restent.`,
    count: 'Nouvelles images', moved: 'La vidéo n’est plus à sa place. Montre-moi où elle se trouve.', locate: 'Chercher la vidéo', locateHint: 'Choisir le fichier vidéo d’où viennent les images.', cancel: 'Annuler', cancelHint: 'Fermer sans extraire d’images.', run: 'Extraire', runHint: 'Extraire les nouvelles images de la vidéo.',
  },
} satisfies Record<Language, unknown>;

/** More images from one video of the project, wherever the file is now. */
export default function MoreImagesDialog({ name, images, language, onCancel, onStart }: {
  name: string; images: number; language: Language; onCancel: () => void;
  /** Resolves to true when the video file has to be found first. */
  onStart: (count: number, locate: boolean, part?: Part) => Promise<boolean>;
}) {
  const s = text[language];
  const [count, setCount] = useState('30');
  const [moved, setMoved] = useState(false);
  const [waiting, setWaiting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const part = useVideoPart();
  async function submit() {
    if (part.part === null) return;
    setWaiting(true);
    setError(null);
    try { setMoved(await onStart(Math.min(1000, Math.max(1, Math.round(Number(count)) || 1)), moved, part.part)); }
    catch (failure) { setError(failure instanceof Error ? failure.message : String(failure)); }
    setWaiting(false);
  }
  return <div className="walkthrough-backdrop" role="presentation">
    <form className="onnx-dialog add-videos" role="dialog" aria-modal="true" aria-labelledby="more-images-title" onKeyDown={(event) => { if (event.key === 'Escape') onCancel(); }} onSubmit={(event) => { event.preventDefault(); void submit(); }}>
      <h2 id="more-images-title">{s.title}</h2>
      <p>{s.intro(name, images)}</p>
      <label className="add-videos-count">{s.count}<input autoFocus type="number" min={1} max={1000} value={count} onChange={(event) => setCount(event.target.value)} /></label>
      <VideoPart state={part} language={language} />
      {moved && <p role="status">{s.moved}</p>}
      {error && <div className="benchmark-error" role="alert">{error}</div>}
      <div className="onnx-actions">
        <button data-hint={s.cancelHint} type="button" className="secondary-button" onClick={onCancel}>{s.cancel}</button>
        <button data-hint={moved ? s.locateHint : s.runHint} type="submit" className="primary-button" disabled={waiting || part.part === null}>{moved ? s.locate : s.run}</button>
      </div>
    </form>
  </div>;
}
