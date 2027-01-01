import { useState } from 'react';
import type { MlLabelingInfo } from './MlLabelingDialog';
import MoreImagesDialog from './MoreImagesDialog';
import { stepText } from './stepText';
import type { Language } from './useTrainer';
import VideoPart, { useVideoPart, type Part } from './VideoPart';

const text = {
  de: {
    title: 'Videos hinzufügen', intro: 'Aus jedem Video werden Bilder ins Projekt geholt, gleichmäßig über die ganze Länge verteilt. Das Video selbst bleibt, wo es ist. Markiert werden sie danach im Schritt „Labeln“.',
    known: 'Schon im Projekt', twin: (name: string) => `Wohl dieselbe Aufnahme wie „${name}“`, allKnown: 'Diese Videos sind alle schon im Projekt.', count: 'Bilder je Video', total: (images: number) => `Zusammen ${images} Bilder`,
    folder: 'Andere auswählen', folderHint: 'Andere Videos auswählen.', more: 'Weitere dazu', moreHint: 'Videos aus einem anderen Ordner zu diesen hinzufügen.', cancel: 'Abbrechen', cancelHint: 'Schließen, ohne etwas hinzuzufügen.', add: 'Hinzufügen', addHint: 'Die Bilder aus den gewählten Videos holen.',
  },
  en: {
    title: 'Add videos', intro: 'Images are taken from each video into the project, evenly spread over its length. The video itself stays where it is. You label them afterwards in the “Label” step.',
    known: 'Already in the project', twin: (name: string) => `Probably the same recording as “${name}”`, allKnown: 'All these videos are already in the project.', count: 'Images per video', total: (images: number) => `${images} images in total`,
    folder: 'Choose others', folderHint: 'Choose other videos.', more: 'Add more', moreHint: 'Add videos from another folder to these.', cancel: 'Cancel', cancelHint: 'Close without adding anything.', add: 'Add', addHint: 'Take the images from the chosen videos.',
  },
  es: {
    title: 'Añadir vídeos', intro: 'De cada vídeo se extraen imágenes para el proyecto, repartidas por toda su duración. El vídeo se queda donde está. Después se etiquetan en el paso «Etiquetar».',
    known: 'Ya está en el proyecto', twin: (name: string) => `Probablemente la misma grabación que «${name}»`, allKnown: 'Todos estos vídeos ya están en el proyecto.', count: 'Imágenes por vídeo', total: (images: number) => `${images} imágenes en total`,
    folder: 'Elegir otros', folderHint: 'Elegir otros vídeos.', more: 'Añadir más', moreHint: 'Añadir vídeos de otra carpeta a estos.', cancel: 'Cancelar', cancelHint: 'Cerrar sin añadir nada.', add: 'Añadir', addHint: 'Extraer las imágenes de los vídeos elegidos.',
  },
  fr: {
    title: 'Ajouter des vidéos', intro: 'Des images sont extraites de chaque vidéo pour le projet, réparties sur toute sa durée. La vidéo reste où elle est. Tu les annotes ensuite à l’étape « Annoter ».',
    known: 'Déjà dans le projet', twin: (name: string) => `Sans doute le même enregistrement que « ${name} »`, allKnown: 'Toutes ces vidéos sont déjà dans le projet.', count: 'Images par vidéo', total: (images: number) => `${images} images au total`,
    folder: 'Choisir d’autres', folderHint: 'Choisir d’autres vidéos.', more: 'En ajouter', moreHint: 'Ajouter des vidéos d’un autre dossier à celles-ci.', cancel: 'Annuler', cancelHint: 'Fermer sans rien ajouter.', add: 'Ajouter', addHint: 'Extraire les images des vidéos choisies.',
  },
} satisfies Record<Language, unknown>;

const clock = (seconds: number) => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;

/** New videos for the project: which ones and how many images. Labeling is the next step, not part of this. */
export default function AddVideosDialog({ info, language, api, framesPerVideo, existing, onMoreImages, onFolder, onMore, onCancel, onAdd }: {
  info: MlLabelingInfo & { appended?: boolean }; language: Language; api: string; framesPerVideo: number;
  /** The video of this name as it is in the project, if more images can be taken from it. */
  existing: (name: string) => { id: string; images: number } | null;
  onMoreImages: (id: string, count: number, locate: boolean, part?: Part) => Promise<boolean>;
  onFolder: () => void; onMore: () => void; onCancel: () => void; onAdd: (videos: number[], count: number, part?: Part) => void;
}) {
  const s = text[language];
  const fresh = info.videos.filter((video) => !video.known);
  const wanted = (videos: MlLabelingInfo['videos']) => videos.filter((video) => !video.known && !video.twin).map((video) => video.index);
  const [chosen, setChosen] = useState<number[]>(() => wanted(info.videos));
  const [shown, setShown] = useState(info.videos);
  if (shown !== info.videos) {  // another list arrived: added files join the ticks, other files replace them
    setShown(info.videos);
    setChosen(info.appended ? [...chosen, ...wanted(info.videos.slice(shown.length))] : wanted(info.videos));
  }
  const part = useVideoPart();
  const [more, setMore] = useState<{ id: string; name: string; images: number } | null>(null);
  const [count, setCount] = useState(String(framesPerVideo));
  const images = Math.min(5000, Math.max(4, Math.round(Number(count)) || 4));

  if (more) return <MoreImagesDialog name={more.name} images={more.images} language={language} onCancel={() => setMore(null)} onStart={async (amount, locate, chosenPart) => { const moved = await onMoreImages(more.id, amount, locate, chosenPart); if (!moved) onCancel(); return moved; }} />;

  return <div className="walkthrough-backdrop" role="presentation">
    <form className="onnx-dialog add-videos" role="dialog" aria-modal="true" aria-labelledby="add-videos-title" onKeyDown={(event) => { if (event.key === 'Escape') onCancel(); }} onSubmit={(event) => { event.preventDefault(); if (part.part !== null) onAdd(chosen, images, part.part); }}>
      <h2 id="add-videos-title">{s.title}</h2>
      <p>{fresh.length ? s.intro : s.allKnown}</p>
      <ul>{info.videos.map((video) => <li key={video.index} className={video.known ? 'known' : ''}><label>
        <input type="checkbox" checked={chosen.includes(video.index)} disabled={video.known} onChange={(event) => setChosen((current) => event.target.checked ? [...current, video.index] : current.filter((index) => index !== video.index))} />
        <img src={`${api}/api/ml-labeling/preview?video=${video.index}&at=0.50`} alt="" loading="lazy" />
        <span><strong>{video.name}</strong><small>{video.known ? s.known : `${video.folder ? `${video.folder} · ` : ''}${clock(video.duration)}${video.twin ? `. ${s.twin(video.twin)}` : ''}`}</small></span>
      </label>{video.known && existing(video.name) && <button data-hint={stepText[language].moreImagesHint} type="button" className="secondary-button add-videos-extra" onClick={() => setMore({ ...existing(video.name)!, name: video.name })}>{stepText[language].moreImages}</button>}</li>)}</ul>
      {fresh.length > 0 && <label className="add-videos-count">{s.count}<input type="number" min={4} max={5000} value={count} onChange={(event) => setCount(event.target.value)} onBlur={() => setCount(String(images))} /><small role="status">{s.total(images * chosen.length)}</small></label>}
      {fresh.length > 0 && <VideoPart state={part} language={language} />}
      <div className="onnx-actions">
        <button data-hint={s.folderHint} type="button" className="secondary-button add-videos-folder" onClick={onFolder}>{s.folder}</button>
        <button data-hint={s.moreHint} type="button" className="secondary-button" onClick={onMore}>{s.more}</button>
        <button data-hint={s.cancelHint} type="button" className="secondary-button" onClick={onCancel}>{s.cancel}</button>
        <button data-hint={s.addHint} type="submit" className="primary-button" disabled={!chosen.length || part.part === null}>{s.add}</button>
      </div>
    </form>
  </div>;
}
