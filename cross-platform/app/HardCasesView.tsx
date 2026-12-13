import { useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react';
import type { StepProps } from './StepsView';
import type { Language } from './useTrainer';

type Box = { x: number; y: number; width: number; height: number; confidence?: number | null };
type Kind = 'still' | 'jump' | 'gap' | 'weak' | 'lost';
type Answer = Box | 'none' | 'skip' | null;
type HardCase = { id: string; kind: Kind; videoName: string; timestamp: number; width: number; height: number; guess: Box | null; at: number; trail: { file: string; ball: Box | null }[]; answer?: Answer };
export type SearchVideo = { id: string; name: string; images: number; found: boolean };
type Info = { cases: HardCase[]; videos: SearchVideo[]; modelKnowsBall: boolean };
type Effort = 'quick' | 'normal' | 'thorough';

const text = {
  de: {
    title: 'Knifflige Bilder finden', intro: 'Dein Modell sucht den Ball an vielen Stellen deiner Videos. Wo es sich irrt oder unsicher ist, fragt es dich. Aus genau diesen Bildern lernt es am meisten.',
    where: 'In welchen Videos?', away: 'Liegt nicht mehr am alten Platz', locate: 'Video suchen', locateHint: 'Zeigen, wo die Videodatei jetzt ist.', other: 'Anderes Video hinzufügen', otherHint: 'Ein Video durchsuchen, das noch nicht im Projekt ist.', images: (n: number) => n ? `${n} Bilder im Projekt` : 'Noch nicht im Projekt',
    how: 'Wie gründlich?', efforts: { quick: 'Schnell', normal: 'Normal', thorough: 'Gründlich' }, effortHints: { quick: '12 Stellen, höchstens 20 Bilder', normal: '30 Stellen, höchstens 40 Bilder', thorough: '80 Stellen, höchstens 80 Bilder' },
    search: 'Suchen', searchHint: 'Den Ball in den gewählten Videos suchen. Jede Suche schaut an anderen Stellen.', again: 'Weitere suchen', againHint: 'Zurück zur Auswahl der Videos. Beantwortete Bilder bleiben.', back: 'Zurück zu den Bildern', noModel: 'Dafür brauchst du zuerst ein Modell, das den Ball kennt.', train: 'Zum Training',
    isBall: 'Ist das der Ball?', whereBall: 'Wo ist der Ball?', why: { still: 'Das Modell sieht hier immer wieder einen Ball, auch zu ganz anderen Zeiten.', jump: 'Der Ball ist laut Modell plötzlich hierher gesprungen.', gap: 'Davor und danach hat das Modell den Ball gesehen, hier nicht.', weak: 'Das Modell war sich nicht sicher.', lost: 'Das Modell hat den Ball hier nicht gefunden.' } as Record<Kind, string>,
    click: 'Klicke im Bild auf den Ball.', adjust: 'Sitzt der Rahmen nicht richtig, klicke auf den Ball oder ziehe in der Lupe einen neuen Rahmen.', smaller: 'Rahmen kleiner', larger: 'Rahmen größer', yes: 'Ja, das ist der Ball', yesHint: 'Den Rahmen als Ball übernehmen.', none: 'Kein Ball zu sehen', noneHint: 'Auch solche Bilder helfen: Das Modell lernt, wo kein Ball ist.', skip: 'Überspringen', skipHint: 'Dieses Bild nicht verwenden.',
    play: 'Bewegung ansehen', playHint: 'Die Sekunde davor und danach abspielen. Oft sieht man den Ball erst dann.', progress: (done: number, all: number) => `${done} von ${all} beantwortet`, picture: 'Bild', loupe: 'Lupe', go: (n: number) => `Bild ${n}`,
    adopt: (n: number) => n === 1 ? '1 Bild übernehmen' : `${n} Bilder übernehmen`, adoptHint: 'Die beantworteten Bilder ins Projekt legen. Spieler und andere Klassen markiert dein Modell gleich mit.', allDone: 'Alles beantwortet', allDoneText: (ball: number, none: number, skip: number) => `${ball} mit Ball, ${none} ohne Ball, ${skip} übersprungen.`, added: 'Die Bilder sind im Projekt. Sieh unter „Prüfen“ noch die Vorschläge für die anderen Klassen durch, dann fließen sie ins nächste Training ein.', check: 'Zum Prüfen',
  },
  en: {
    title: 'Find tricky images', intro: 'Your model looks for the ball at many places in your videos. Where it is wrong or unsure, it asks you. It learns the most from exactly these images.',
    where: 'In which videos?', away: 'No longer where it was', locate: 'Find video', locateHint: 'Show where the video file is now.', other: 'Add another video', otherHint: 'Search a video that is not in the project yet.', images: (n: number) => n ? `${n} images in the project` : 'Not in the project yet',
    how: 'How thorough?', efforts: { quick: 'Quick', normal: 'Normal', thorough: 'Thorough' }, effortHints: { quick: '12 places, 20 images at most', normal: '30 places, 40 images at most', thorough: '80 places, 80 images at most' },
    search: 'Search', searchHint: 'Look for the ball in the chosen videos. Every search looks at other places.', again: 'Search for more', againHint: 'Back to the choice of videos. Answered images stay.', back: 'Back to the images', noModel: 'You need a model that knows the ball first.', train: 'Go to training',
    isBall: 'Is this the ball?', whereBall: 'Where is the ball?', why: { still: 'The model sees a ball here again and again, even at quite different times.', jump: 'According to the model, the ball suddenly jumped here.', gap: 'The model saw the ball before and after this, but not here.', weak: 'The model was not sure.', lost: 'The model did not find the ball here.' } as Record<Kind, string>,
    click: 'Click the ball in the picture.', adjust: 'If the frame does not fit, click the ball or drag a new frame in the loupe.', smaller: 'Smaller frame', larger: 'Larger frame', yes: 'Yes, this is the ball', yesHint: 'Take the frame as the ball.', none: 'No ball to be seen', noneHint: 'Such images help too: the model learns where there is no ball.', skip: 'Skip', skipHint: 'Do not use this image.',
    play: 'See it move', playHint: 'Play the second before and after. Often that is when you see the ball.', progress: (done: number, all: number) => `${done} of ${all} answered`, picture: 'Picture', loupe: 'Loupe', go: (n: number) => `Image ${n}`,
    adopt: (n: number) => n === 1 ? 'Add 1 image' : `Add ${n} images`, adoptHint: 'Put the answered images into the project. Your model marks players and other classes along the way.', allDone: 'All answered', allDoneText: (ball: number, none: number, skip: number) => `${ball} with a ball, ${none} without, ${skip} skipped.`, added: 'The images are in the project. Look through the suggestions for the other classes under “Check”, then they go into the next training.', check: 'Go to checking',
  },
  es: {
    title: 'Encontrar imágenes difíciles', intro: 'Tu modelo busca el balón en muchos puntos de tus vídeos. Donde se equivoca o duda, te pregunta. De esas imágenes es de las que más aprende.',
    where: '¿En qué vídeos?', away: 'Ya no está donde estaba', locate: 'Buscar vídeo', locateHint: 'Indicar dónde está ahora el archivo de vídeo.', other: 'Añadir otro vídeo', otherHint: 'Buscar en un vídeo que aún no está en el proyecto.', images: (n: number) => n ? `${n} imágenes en el proyecto` : 'Aún no está en el proyecto',
    how: '¿Con cuánto detalle?', efforts: { quick: 'Rápido', normal: 'Normal', thorough: 'A fondo' }, effortHints: { quick: '12 puntos, 20 imágenes como máximo', normal: '30 puntos, 40 imágenes como máximo', thorough: '80 puntos, 80 imágenes como máximo' },
    search: 'Buscar', searchHint: 'Buscar el balón en los vídeos elegidos. Cada búsqueda mira en otros puntos.', again: 'Buscar más', againHint: 'Volver a la elección de vídeos. Las imágenes respondidas se conservan.', back: 'Volver a las imágenes', noModel: 'Primero necesitas un modelo que conozca el balón.', train: 'Ir al entrenamiento',
    isBall: '¿Es esto el balón?', whereBall: '¿Dónde está el balón?', why: { still: 'El modelo ve aquí un balón una y otra vez, incluso en momentos muy distintos.', jump: 'Según el modelo, el balón saltó aquí de repente.', gap: 'El modelo vio el balón antes y después, pero no aquí.', weak: 'El modelo no estaba seguro.', lost: 'El modelo no encontró el balón aquí.' } as Record<Kind, string>,
    click: 'Haz clic en el balón de la imagen.', adjust: 'Si el marco no encaja, haz clic en el balón o dibuja un marco nuevo en la lupa.', smaller: 'Marco más pequeño', larger: 'Marco más grande', yes: 'Sí, es el balón', yesHint: 'Tomar el marco como balón.', none: 'No se ve ningún balón', noneHint: 'Estas imágenes también ayudan: el modelo aprende dónde no hay balón.', skip: 'Omitir', skipHint: 'No usar esta imagen.',
    play: 'Ver el movimiento', playHint: 'Reproducir el segundo anterior y el posterior. A menudo es cuando se ve el balón.', progress: (done: number, all: number) => `${done} de ${all} respondidas`, picture: 'Imagen', loupe: 'Lupa', go: (n: number) => `Imagen ${n}`,
    adopt: (n: number) => n === 1 ? 'Añadir 1 imagen' : `Añadir ${n} imágenes`, adoptHint: 'Poner en el proyecto las imágenes respondidas. Tu modelo marca a la vez jugadores y otras clases.', allDone: 'Todo respondido', allDoneText: (ball: number, none: number, skip: number) => `${ball} con balón, ${none} sin balón, ${skip} omitidas.`, added: 'Las imágenes están en el proyecto. Revisa en «Revisar» las sugerencias para las demás clases y entrarán en el próximo entrenamiento.', check: 'Ir a revisar',
  },
  fr: {
    title: 'Trouver les images difficiles', intro: 'Ton modèle cherche le ballon à de nombreux endroits de tes vidéos. Là où il se trompe ou hésite, il te demande. C’est de ces images qu’il apprend le plus.',
    where: 'Dans quelles vidéos ?', away: 'N’est plus à sa place', locate: 'Chercher la vidéo', locateHint: 'Montrer où se trouve maintenant le fichier vidéo.', other: 'Ajouter une autre vidéo', otherHint: 'Chercher dans une vidéo qui n’est pas encore dans le projet.', images: (n: number) => n ? `${n} images dans le projet` : 'Pas encore dans le projet',
    how: 'Avec quelle précision ?', efforts: { quick: 'Rapide', normal: 'Normal', thorough: 'Approfondi' }, effortHints: { quick: '12 endroits, 20 images au plus', normal: '30 endroits, 40 images au plus', thorough: '80 endroits, 80 images au plus' },
    search: 'Chercher', searchHint: 'Chercher le ballon dans les vidéos choisies. Chaque recherche regarde à d’autres endroits.', again: 'En chercher d’autres', againHint: 'Revenir au choix des vidéos. Les images déjà traitées restent.', back: 'Revenir aux images', noModel: 'Il te faut d’abord un modèle qui connaît le ballon.', train: 'Aller à l’entraînement',
    isBall: 'Est-ce le ballon ?', whereBall: 'Où est le ballon ?', why: { still: 'Le modèle voit ici un ballon encore et encore, même à des moments très différents.', jump: 'Selon le modèle, le ballon a soudain sauté ici.', gap: 'Le modèle a vu le ballon avant et après, mais pas ici.', weak: 'Le modèle n’était pas sûr.', lost: 'Le modèle n’a pas trouvé le ballon ici.' } as Record<Kind, string>,
    click: 'Clique sur le ballon dans l’image.', adjust: 'Si le cadre n’est pas bon, clique sur le ballon ou trace un nouveau cadre dans la loupe.', smaller: 'Cadre plus petit', larger: 'Cadre plus grand', yes: 'Oui, c’est le ballon', yesHint: 'Prendre le cadre comme ballon.', none: 'Aucun ballon visible', noneHint: 'Ces images aident aussi : le modèle apprend où il n’y a pas de ballon.', skip: 'Passer', skipHint: 'Ne pas utiliser cette image.',
    play: 'Voir le mouvement', playHint: 'Lire la seconde avant et après. C’est souvent là qu’on voit le ballon.', progress: (done: number, all: number) => `${done} sur ${all} traitées`, picture: 'Image', loupe: 'Loupe', go: (n: number) => `Image ${n}`,
    adopt: (n: number) => n === 1 ? 'Ajouter 1 image' : `Ajouter ${n} images`, adoptHint: 'Mettre dans le projet les images traitées. Ton modèle marque en même temps les joueurs et les autres classes.', allDone: 'Tout est traité', allDoneText: (ball: number, none: number, skip: number) => `${ball} avec ballon, ${none} sans ballon, ${skip} passées.`, added: 'Les images sont dans le projet. Regarde encore sous « Vérifier » les propositions pour les autres classes ; elles serviront au prochain entraînement.', check: 'Aller vérifier',
  },
} satisfies Record<Language, unknown>;

export const hardCasesTitle = (language: Language) => text[language].title;
export const hardCasesIntro = (language: Language) => text[language].intro;

const centre = (box: Box): [number, number] => [box.x + box.width / 2, box.y + box.height / 2];
const isBox = (answer: Answer | undefined): answer is Box => typeof answer === 'object' && answer !== null;

/** Where the model has trouble with the ball: choose videos, answer picture by picture, add them to the project. */
export default function HardCasesView({ trainer, go }: StepProps) {
  const { api, isWorking, language, post, worker } = trainer;
  const s = text[language];
  const [info, setInfo] = useState<Info | null>(null);
  const [chosen, setChosen] = useState<Set<string> | null>(null);
  const [effort, setEffort] = useState<Effort>('normal');
  const [searching, setSearching] = useState(false);
  const [current, setCurrent] = useState<string | null>(null);
  const [adopted, setAdopted] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (isWorking || !worker?.projectRoot) return;
    let active = true;
    post('/api/hard-cases').then((result) => { if (active) setInfo(result as unknown as Info); }, (failure) => { if (active) setError(String(failure)); });
    return () => { active = false; };
  }, [isWorking, worker?.projectRoot]);

  // Those with a suggestion first: one key each.
  const cases = useMemo(() => [...(info?.cases ?? [])].sort((a, b) => Number(b.guess !== null) - Number(a.guess !== null)), [info]);
  const open = cases.filter((item) => item.answer == null);
  const item = cases.find((entry) => entry.id === current) ?? open[0] ?? null;
  const ready = cases.filter((entry) => entry.answer && entry.answer !== 'skip').length;
  const selected = chosen ?? new Set((info?.videos ?? []).filter((video) => video.found).map((video) => video.id));

  async function attempt(action: () => Promise<unknown>) {
    setError(null);
    try { await action(); return true; } catch (failure) { setError(failure instanceof Error ? failure.message : String(failure)); return false; }
  }
  async function chooseVideo(videoID: string) {
    await attempt(async () => {
      const added = await post('/api/hard-cases/video', { videoID }) as { id: string };
      setInfo(await post('/api/hard-cases') as unknown as Info);
      setChosen(new Set([...selected, added.id]));
    });
  }
  async function answer(target: HardCase, value: Answer) {
    if (!await attempt(() => post('/api/hard-cases/answer', { id: target.id, answer: value }))) return;
    setInfo((now) => now && { ...now, cases: now.cases.map((entry) => entry.id === target.id ? { ...entry, answer: value } : entry) });
    const place = cases.indexOf(target);
    setCurrent([...cases.slice(place + 1), ...cases.slice(0, place)].find((entry) => entry.answer == null)?.id ?? null);
  }
  const adopt = <button data-hint={s.adoptHint} type="button" className={open.length ? 'secondary-button' : 'primary-button'} disabled={!ready || isWorking} onClick={() => void attempt(async () => { await post('/api/hard-cases/adopt', {}); setAdopted(true); setCurrent(null); })}>{s.adopt(ready)}</button>;
  const again = <button data-hint={s.againHint} type="button" className="secondary-button" onClick={() => { setSearching(true); setAdopted(false); }} disabled={isWorking}>{s.again}</button>;
  const problem = error && <div className="benchmark-error" role="alert">{error}</div>;

  if (!info) return <div className="steps-empty">{problem}</div>;

  if (adopted && !isWorking && !worker?.error) return <div className="steps-empty"><h2>{worker?.message}</h2><p>{s.added}</p>
    <div className="steps-actions">{again}<button data-hint={s.check} type="button" className="primary-button" onClick={() => go(2)}>{s.check}</button></div></div>;

  if (!cases.length || searching) return <div className="steps-scroll"><div className="steps-content hard-setup">
    <div className="steps-title"><div><h2>{s.title}</h2><p>{s.intro}</p></div>{cases.length > 0 && <button data-hint={s.back} type="button" className="secondary-button" onClick={() => setSearching(false)}>{s.back}</button>}</div>
    {!info.modelKnowsBall ? <div className="steps-offer"><span>{s.noModel}</span><button data-hint={s.train} type="button" onClick={() => go(3)}>{s.train}</button></div> : <>
      {!cases.length && worker?.operation === 'ready' && worker.jobs?.recent?.[0]?.type === 'hard-cases' && <p role="status">{worker.message}</p>}
      <section className="steps-panel"><h3>{s.where}</h3>
        <ul className="hard-videos">{info.videos.map((video) => <li key={video.id}>
          <label><input type="checkbox" checked={video.found && selected.has(video.id)} disabled={!video.found || isWorking} onChange={(event) => { const next = new Set(selected); if (event.target.checked) next.add(video.id); else next.delete(video.id); setChosen(next); }} />
            <span><strong>{video.name}</strong><small>{video.found ? s.images(video.images) : s.away}</small></span></label>
          {!video.found && <button data-hint={s.locateHint} type="button" className="secondary-button" onClick={() => void chooseVideo(video.id)} disabled={isWorking}>{s.locate}</button>}
        </li>)}</ul>
        <button data-hint={s.otherHint} type="button" className="steps-link" onClick={() => void chooseVideo('')} disabled={isWorking}>{s.other}</button>
      </section>
      <section className="steps-panel"><h3>{s.how}</h3>
        <div className="steps-modes hard-efforts" role="group">{(['quick', 'normal', 'thorough'] as Effort[]).map((name) => <button key={name} data-hint={s.effortHints[name]} type="button" aria-pressed={effort === name} onClick={() => setEffort(name)}><strong>{s.efforts[name]}</strong><small>{s.effortHints[name]}</small></button>)}</div>
      </section>
      {problem}
      <div className="steps-actions"><button data-hint={s.searchHint} type="button" className="primary-button" disabled={isWorking || ![...selected].some((id) => info.videos.some((video) => video.id === id && video.found))} onClick={() => void attempt(async () => { await post('/api/hard-cases/find', { videos: [...selected], effort }); setSearching(false); setCurrent(null); })}>{s.search}</button></div>
    </>}
  </div></div>;

  const strip = <nav className="hard-strip" aria-label={s.progress(cases.length - open.length, cases.length)}>{cases.map((entry, index) => <button key={entry.id} data-hint={s.go(index + 1)} aria-label={s.go(index + 1)} aria-current={entry === item ? 'true' : undefined} type="button" className={entry.answer == null ? '' : isBox(entry.answer) ? 'ball' : entry.answer} onClick={() => setCurrent(entry.id)} />)}</nav>;

  if (!item) return <div className="steps-empty"><h2>{s.allDone}</h2><p>{s.allDoneText(cases.filter((entry) => isBox(entry.answer)).length, cases.filter((entry) => entry.answer === 'none').length, cases.filter((entry) => entry.answer === 'skip').length)}</p>{strip}{problem}<div className="steps-actions">{again}{adopt}</div></div>;
  return <Question key={item.id} item={item} api={api} s={s} ballSize={ballSize(item, cases)} busy={isWorking} strip={strip} problem={problem}
    progress={s.progress(cases.length - open.length, cases.length)} onAnswer={(value) => answer(item, value)}
    onMove={(by) => { const next = cases[cases.indexOf(item) + by]; if (next) setCurrent(next.id); }} actions={<>{again}{adopt}</>} />;
}

/** How large a ball is here: what the model saw nearby, otherwise in the other pictures. */
function ballSize(item: HardCase, cases: HardCase[]): number {
  const middle = (boxes: (Box | null)[]) => { const sizes = boxes.flatMap((box) => box ? [Math.max(box.width, box.height)] : []).sort((a, b) => a - b); return sizes[Math.floor(sizes.length / 2)]; };
  return middle(item.trail.map((moment) => moment.ball)) ?? middle(cases.filter((entry) => entry.width === item.width).map((entry) => isBox(entry.answer) ? entry.answer : entry.guess)) ?? item.width * 0.012;
}

function Question({ item, api, s, ballSize: size, busy, strip, problem, progress, onAnswer, onMove, actions }: {
  item: HardCase; api: string; s: (typeof text)[Language]; ballSize: number; busy: boolean; strip: React.ReactNode; problem: React.ReactNode; progress: string;
  onAnswer: (value: Answer) => Promise<void>; onMove: (by: number) => void; actions: React.ReactNode;
}) {
  const [mark, setMark] = useState<Box | null>(isBox(item.answer) ? item.answer : item.answer === 'none' ? null : item.guess);
  const [look, setLook] = useState<[number, number]>(mark ? centre(mark) : [item.width / 2, item.height / 2]);
  const [moment, setMoment] = useState<number | null>(null);
  const [saving, setSaving] = useState(false);
  const url = (index: number) => `${api}/api/hard-cases/image?file=${encodeURIComponent(item.trail[index].file)}`;

  // The moving pictures are fetched ahead, so that playing does not flicker.
  const ahead = useRef<HTMLImageElement[]>([]);
  useEffect(() => { ahead.current = item.trail.map((_, index) => { const image = new Image(); image.src = url(index); return image; }); }, []);
  useEffect(() => {
    if (moment === null) return;
    const timer = window.setTimeout(() => setMoment(moment + 1 < item.trail.length ? moment + 1 : null), moment + 1 < item.trail.length ? 1000 / 6 : 500);
    return () => window.clearTimeout(timer);
  }, [moment]);

  async function give(value: Answer) {
    if (saving || busy) return;
    setSaving(true);
    (document.activeElement as HTMLElement | null)?.blur();
    await onAnswer(value);
    setSaving(false);
  }
  function place(next: Box, follow: boolean) { setMoment(null); setMark({ ...next, confidence: null }); if (follow) setLook(centre(next)); }
  function scale(factor: number) { if (mark) { const [x, y] = centre(mark); const width = Math.max(4, mark.width * factor), height = Math.max(4, mark.height * factor); setMark({ x: x - width / 2, y: y - height / 2, width, height, confidence: null }); } }

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target?.closest('input, select, textarea, [role="dialog"], dialog, .steps-menus') || event.metaKey || event.ctrlKey || event.altKey || event.repeat) return;
      if (event.key === 'Enter' && mark && !target?.closest('button')) { event.preventDefault(); void give(mark); }
      else if (event.key === '0') void give('none');
      else if (event.key.toLowerCase() === 's') void give('skip');
      else if (event.key === ' ' && !target?.closest('button')) { event.preventDefault(); setMoment(0); }
      else if (event.key === 'ArrowRight') onMove(1);
      else if (event.key === 'ArrowLeft') onMove(-1);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

  const shown = moment ?? item.at;
  const still = moment === null;
  // The loupe keeps its enlargement while the frame in it is changed.
  const [radius] = useState(Math.max(size * 3.2, item.width * 0.03));
  const picture = { src: url(shown), width: item.width, height: item.height, mark: still ? mark : null, size };
  const minutes = `${Math.floor(item.timestamp / 60)}:${String(Math.floor(item.timestamp % 60)).padStart(2, '0')}`;
  return <div className="steps-editor asking hard">
    <section className="steps-work">
      <Picture {...picture} label={s.picture} view={[0, 0, item.width, item.height]} onPlace={(box) => place(box, true)} onHover={mark ? undefined : setLook} frame={mark ? undefined : [look, radius]} />
      <div className="hard-bar">{strip}{actions}</div>
    </section>
    <aside className="steps-question">
      <p aria-live="polite">{progress}</p>
      <Picture {...picture} className="hard-loupe" label={s.loupe} view={[look[0] - radius, look[1] - radius, radius * 2, radius * 2]} onPlace={(box) => place(box, false)} />
      <div className="hard-tools"><button data-hint={s.playHint} type="button" className="secondary-button" onClick={() => setMoment(0)}>{s.play}</button>
        <button data-hint={s.smaller} aria-label={s.smaller} type="button" className="secondary-button" disabled={!mark} onClick={() => scale(0.88)}>−</button><button data-hint={s.larger} aria-label={s.larger} type="button" className="secondary-button" disabled={!mark} onClick={() => scale(1.14)}>+</button></div>
      <div><h2>{mark ? s.isBall : s.whereBall}</h2><p>{s.why[item.kind]} {mark ? s.adjust : s.click}</p></div>
      <button data-hint={s.yesHint} type="button" className="primary-button" disabled={!mark || saving || busy} onClick={() => mark && void give(mark)}>{s.yes} <kbd>Enter</kbd></button>
      <button data-hint={s.noneHint} type="button" className="secondary-button" disabled={saving || busy} onClick={() => void give('none')}>{s.none} <kbd>0</kbd></button>
      <button data-hint={s.skipHint} type="button" className="secondary-button" disabled={saving || busy} onClick={() => void give('skip')}>{s.skip} <kbd>S</kbd></button>
      {problem}
      <p className="hard-source">{item.videoName}, {minutes}</p>
    </aside>
  </div>;
}

/** The image or a part of it. A click puts a frame of the usual ball size there, dragging draws one. */
function Picture({ src, width, height, view, mark, size, label, className, frame, onPlace, onHover }: {
  src: string; width: number; height: number; view: [number, number, number, number]; mark: Box | null; size: number; label: string; className?: string;
  frame?: [[number, number], number]; onPlace: (box: Box) => void; onHover?: (point: [number, number]) => void;
}) {
  const svg = useRef<SVGSVGElement>(null);
  const start = useRef<[number, number] | null>(null);
  const [draft, setDraft] = useState<Box | null>(null);
  function at(event: ReactPointerEvent): [number, number] {
    const matrix = svg.current?.getScreenCTM();
    if (!matrix) return [0, 0];
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
    return [Math.min(width, Math.max(0, point.x)), Math.min(height, Math.max(0, point.y))];
  }
  const unit = () => 1 / (svg.current?.getScreenCTM()?.a || 1);
  const box = draft ?? mark;
  return <svg ref={svg} className={className ?? 'hard-picture'} role="img" aria-label={label} viewBox={view.join(' ')}
    onPointerDown={(event) => { if (event.button !== 0) return; event.preventDefault(); event.currentTarget.setPointerCapture(event.pointerId); start.current = at(event); }}
    onPointerMove={(event) => {
      const [x, y] = at(event);
      if (!start.current) { onHover?.([x, y]); return; }
      const [x0, y0] = start.current;
      if (Math.hypot(x - x0, y - y0) > 6 * unit()) setDraft({ x: Math.min(x, x0), y: Math.min(y, y0), width: Math.max(2, Math.abs(x - x0)), height: Math.max(2, Math.abs(y - y0)) });
    }}
    onPointerUp={() => {
      if (!start.current) return;
      const [x, y] = start.current;
      start.current = null;
      onPlace(draft ?? { x: x - size / 2, y: y - size / 2, width: size, height: size });
      setDraft(null);
    }}
    onPointerCancel={() => { start.current = null; setDraft(null); }}>
    <image href={src} width={width} height={height} />
    {frame && <rect className="hard-frame" x={frame[0][0] - frame[1]} y={frame[0][1] - frame[1]} width={frame[1] * 2} height={frame[1] * 2} vectorEffect="non-scaling-stroke" />}
    {box && <rect className="hard-mark" x={box.x} y={box.y} width={box.width} height={box.height} vectorEffect="non-scaling-stroke" />}
  </svg>;
}
