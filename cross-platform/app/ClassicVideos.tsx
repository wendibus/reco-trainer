import { useState } from 'react';
import MoreImagesDialog from './MoreImagesDialog';
import { stepText } from './stepText';
import type { Trainer } from './useTrainer';

/** Videos in the sidebar of the classic interface: add some, or take more images from one. */
export default function ClassicVideos({ trainer }: { trainer: Trainer }) {
  const { chooseNewVideos, folderName, frames, isWorking, language, moreImages, videoNames, workerOnline } = trainer;
  const s = stepText[language];
  const [more, setMore] = useState<{ id: string; name: string; images: number } | null>(null);
  if (!folderName) return null;

  return <>
    <button data-hint={s.addFilesHint} type="button" className="secondary-button folder-button" onClick={() => void chooseNewVideos('files')} disabled={!workerOnline || isWorking}>＋&nbsp; {s.addVideos}</button>
    <ul className="classic-videos">{videoNames.map((name) => {
      const own = frames.filter((frame) => (frame.videoName ?? '') === name);
      const source = own[0]?.videoID;
      if (!source || source.startsWith('import-') || own.some((frame) => frame.mlLabeling?.crop)) return null;
      return <li key={name}><span>{name}</span><button data-hint={s.moreImagesHint} type="button" onClick={() => setMore({ id: source, name, images: own.length })} disabled={!workerOnline || isWorking}>{s.moreImages}</button></li>;
    })}</ul>
    {more && <MoreImagesDialog name={more.name} images={more.images} language={language} onCancel={() => setMore(null)} onStart={async (count, locate, part) => { const moved = await moreImages(more.id, count, locate, part); if (!moved) setMore(null); return moved; }} />}
  </>;
}
