import { useEffect, useRef, useState } from 'react';
import type { Language, Sport, Trainer } from './useTrainer';

export type ProjectEntry = { id: string; name: string; place: string; current: boolean; missing: boolean; sport: Sport | null; images: number };

const text = {
  de: {
    menu: 'Projekt wechseln oder ein neues anlegen.', none: 'Projekt', recent: 'Zuletzt geöffnet', open: 'Dieses Projekt öffnen.', images: (n: number) => n === 1 ? '1 Bild' : `${n} Bilder`, missing: 'Gerade nicht erreichbar',
    fresh: 'Neues Projekt', freshHint: 'Ein leeres Projekt anlegen.', other: 'Anderen Ordner öffnen', otherHint: 'Einen Arbeitsordner auswählen, der nicht in der Liste steht.',
    name: 'Name', nameExample: 'z. B. Heimspiele 2026', sport: 'Sportart', sportHint: 'Danach richten sich die Labels.', place: (path: string) => `Wird gespeichert unter: ${path}`, otherPlace: 'Anderen Speicherort auswählen', cancel: 'Abbrechen', cancelHint: 'Schließen, ohne ein Projekt anzulegen.', create: 'Anlegen', createHint: 'Das Projekt anlegen und öffnen.',
  },
  en: {
    menu: 'Switch to another project or create one.', none: 'Project', recent: 'Opened recently', open: 'Open this project.', images: (n: number) => n === 1 ? '1 image' : `${n} images`, missing: 'Not reachable right now',
    fresh: 'New project', freshHint: 'Create an empty project.', other: 'Open another folder', otherHint: 'Choose a working folder that is not in the list.',
    name: 'Name', nameExample: 'e.g. Home games 2026', sport: 'Sport', sportHint: 'It decides which labels there are.', place: (path: string) => `Stored in: ${path}`, otherPlace: 'Choose another place', cancel: 'Cancel', cancelHint: 'Close without creating a project.', create: 'Create', createHint: 'Create the project and open it.',
  },
  es: {
    menu: 'Cambiar de proyecto o crear uno.', none: 'Proyecto', recent: 'Abiertos recientemente', open: 'Abrir este proyecto.', images: (n: number) => n === 1 ? '1 imagen' : `${n} imágenes`, missing: 'No disponible ahora',
    fresh: 'Proyecto nuevo', freshHint: 'Crear un proyecto vacío.', other: 'Abrir otra carpeta', otherHint: 'Elegir una carpeta de trabajo que no está en la lista.',
    name: 'Nombre', nameExample: 'p. ej. Partidos en casa 2026', sport: 'Deporte', sportHint: 'Determina qué etiquetas hay.', place: (path: string) => `Se guarda en: ${path}`, otherPlace: 'Elegir otro lugar', cancel: 'Cancelar', cancelHint: 'Cerrar sin crear un proyecto.', create: 'Crear', createHint: 'Crear el proyecto y abrirlo.',
  },
  fr: {
    menu: 'Changer de projet ou en créer un.', none: 'Projet', recent: 'Ouverts récemment', open: 'Ouvrir ce projet.', images: (n: number) => n === 1 ? '1 image' : `${n} images`, missing: 'Inaccessible pour le moment',
    fresh: 'Nouveau projet', freshHint: 'Créer un projet vide.', other: 'Ouvrir un autre dossier', otherHint: 'Choisir un dossier de travail qui n’est pas dans la liste.',
    name: 'Nom', nameExample: 'p. ex. Matchs à domicile 2026', sport: 'Sport', sportHint: 'Il détermine les annotations possibles.', place: (path: string) => `Enregistré dans : ${path}`, otherPlace: 'Choisir un autre emplacement', cancel: 'Annuler', cancelHint: 'Fermer sans créer de projet.', create: 'Créer', createHint: 'Créer le projet et l’ouvrir.',
  },
} satisfies Record<Language, unknown>;

export function sportOptions(t: Trainer['t']): [Sport, string][] {
  return [['basketball', 'Basketball'], ['football', t.football], ['futsal', 'Futsal'], ['handball', 'Handball'], ['hockey', 'Hockey'], ['rugby', 'Rugby'], ['lacrosse', 'Lacrosse'], ['american_football', t.americanFootball]];
}

/** Projects opened before, a new one, or any other folder. Used in the header menu and on the start page. */
export function ProjectList({ trainer, onDone, onNew }: { trainer: Trainer; onDone?: () => void; onNew: () => void }) {
  const { language, post, isWorking, workerOnline, chooseFolder, openProject, worker } = trainer;
  const s = text[language];
  const [projects, setProjects] = useState<ProjectEntry[]>([]);
  useEffect(() => {
    if (!workerOnline) return;
    let active = true;
    post('/api/projects').then((result) => { if (active) setProjects((result as { projects?: ProjectEntry[] }).projects ?? []); }, () => undefined);
    return () => { active = false; };
  }, [workerOnline, worker?.selectedFolder]);
  const locked = isWorking || !workerOnline;
  return <div className="project-list">
    {projects.length > 0 && <><small>{s.recent}</small>
      <ul>{projects.map((project) => <li key={project.id}><button data-hint={s.open} type="button" aria-current={project.current || undefined} disabled={locked || project.missing || project.current} onClick={() => { onDone?.(); void openProject({ id: project.id }); }}>
        <strong>{project.name}</strong><span>{project.missing ? s.missing : s.images(project.images)}</span>
      </button></li>)}</ul></>}
    <button data-hint={s.freshHint} type="button" className="project-new" disabled={locked} onClick={() => { onDone?.(); onNew(); }}>{s.fresh}</button>
    <button data-hint={s.otherHint} type="button" disabled={locked} onClick={() => { onDone?.(); void chooseFolder(); }}>{s.other}</button>
  </div>;
}

/** Name and sport of a new project; the place is suggested. */
export function NewProjectDialog({ trainer, onClose }: { trainer: Trainer; onClose: () => void }) {
  const { language, post, openProject, t } = trainer;
  const s = text[language];
  const [name, setName] = useState('');
  const [sport, setSport] = useState<Sport>(trainer.sport);
  const [home, setHome] = useState('');
  const [otherPlace, setOtherPlace] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [waiting, setWaiting] = useState(false);
  useEffect(() => { post('/api/projects').then((result) => setHome((result as { home?: string }).home ?? ''), () => undefined); }, []);
  async function create() {
    setWaiting(true);
    const failure = await openProject({ name: name.trim(), sport, otherPlace });
    setWaiting(false);
    if (failure) setError(failure); else onClose();
  }
  return <div className="walkthrough-backdrop" role="presentation">
    <form className="onnx-dialog new-project" role="dialog" aria-modal="true" aria-labelledby="new-project-title" onKeyDown={(event) => { if (event.key === 'Escape') onClose(); }} onSubmit={(event) => { event.preventDefault(); void create(); }}>
      <h2 id="new-project-title">{s.fresh}</h2>
      <label>{s.name}<input autoFocus required maxLength={80} placeholder={s.nameExample} value={name} onChange={(event) => setName(event.target.value)} /></label>
      <label>{s.sport}<select value={sport} onChange={(event) => setSport(event.target.value as Sport)}>{sportOptions(t).map(([key, label]) => <option key={key} value={key}>{label}</option>)}</select><small>{s.sportHint}</small></label>
      {!otherPlace && home && <small>{s.place(home)}</small>}
      <label className="cuda-toggle"><input type="checkbox" checked={otherPlace} onChange={(event) => setOtherPlace(event.target.checked)} />{s.otherPlace}</label>
      {error && <div className="benchmark-error" role="alert">{error}</div>}
      <div className="onnx-actions"><button data-hint={s.cancelHint} type="button" className="secondary-button" onClick={onClose}>{s.cancel}</button><button data-hint={s.createHint} type="submit" className="primary-button" disabled={!name.trim() || waiting}>{s.create}</button></div>
    </form>
  </div>;
}

/** The name of the open project in the header, with the list behind it. */
export default function ProjectMenu({ trainer, onNew }: { trainer: Trainer; onNew: () => void }) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  const s = text[trainer.language];
  useEffect(() => {
    if (!open) return;
    const outside = (event: PointerEvent) => { if (!ref.current?.contains(event.target as Node)) setOpen(false); };
    const escape = (event: KeyboardEvent) => { if (event.key === 'Escape') setOpen(false); };
    window.addEventListener('pointerdown', outside);
    window.addEventListener('keydown', escape);
    return () => { window.removeEventListener('pointerdown', outside); window.removeEventListener('keydown', escape); };
  }, [open]);
  return <div className="project-menu" ref={ref}>
    <button data-hint={s.menu} type="button" className="project-name" aria-expanded={open} onClick={() => setOpen(!open)}><span>{trainer.folderName || s.none}</span><svg width="10" height="6" viewBox="0 0 10 6" aria-hidden="true"><path d="M1 1l4 4 4-4" fill="none" stroke="currentColor" strokeWidth="1.6" /></svg></button>
    {open && <div className="steps-menu"><ProjectList trainer={trainer} onDone={() => setOpen(false)} onNew={onNew} /></div>}
  </div>;
}
