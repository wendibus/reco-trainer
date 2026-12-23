import { useEffect, useRef, useState } from 'react';
import { hintText } from './hints';

type Language = 'de' | 'en' | 'es' | 'fr';

export type JobStatus = 'queued' | 'running' | 'cancelling' | 'cancelled' | 'done' | 'failed';
export type Job = {
  id: string; type: string; status: JobStatus; cancellable: boolean;
  progress?: number | null; message?: string; error?: string | null; operation?: string;
  stage?: { index: number; count: number; label: string } | null;
  detail?: { phase: 'probe' | 'extract'; videoIndex: number; videoCount: number; videoName: string; framesDone: number; framesTarget: number; startedAt: number } | null;
  startedAt?: number | null; elapsedSeconds?: number; etaSeconds?: number | null;
  result?: Record<string, unknown> | null;
};
export type Jobs = { current: Job | null; queue: Job[]; recent: Job[] };

type Props = {
  api: string;
  language: Language;
  /** Job list from the regular /api/status poll - used while the event stream is not connected. */
  fallback?: Jobs;
  cancel: (jobId: string) => Promise<unknown>;
  /** Called when a job ends, so the page reloads project data at once. */
  onJobEnded?: (job: Job) => void;
  /** Optional extra content for a finished job (for example "Show folder" after an export). */
  renderResult?: (job: Job, close: () => void) => React.ReactNode;
  /** Cancels a running tracking simulation; `keep` keeps the frames analysed so far as a shorter simulation. */
  cancelSimulation?: (keep: boolean) => Promise<unknown>;
  /** Cancels a running training; `keep` files the best model so far in the library. */
  cancelTraining?: (keep: boolean) => Promise<unknown>;
};

/** The localized name of a job type ("ml-labeling" -> "Labeling"). */
export function jobTitle(language: Language, kind: string) {
  return text[language].titles[kind] ?? text[language].fallbackTitle;
}

const SHOW_AFTER_SECONDS = 0.8;

const text: Record<Language, {
  titles: Record<string, string>; fallbackTitle: string; step: (index: number, count: number, label: string) => string;
  probe: (index: number, count: number) => string; video: (index: number, count: number) => string; frames: (done: number, target: number) => string;
  elapsed: (value: string) => string; remaining: (value: string) => string; queued: (count: number) => string;
  cancel: string; cancelling: string; confirmCancel: string; confirmCancelTraining: string; minimize: string; restore: string; close: string;
  done: string; failed: string; cancelled: string; working: string;
  simAsk: string; simAskEarly: string; simKeep: string; simDelete: string; simContinue: string;
  trainAsk: string; trainAskBatch: string; trainKeep: string; trainDiscard: string; trainContinue: string;
}> = {
  de: {
    titles: { 'add-videos': 'Videos hinzufügen', 'reco-view': 'Ball-Tracking wie in Reco', 'share-prepare': 'Persönliches entfernen', 'hard-cases': 'Knifflige Bilder suchen', 'adopt-hard-cases': 'Knifflige Bilder übernehmen', 'more-images': 'Mehr Bilder holen', 'ml-labeling': 'Labeling', 'train-batch': 'Batch-Training', 'hub-install': 'Modell aus dem Hub laden', 'hub-share': 'Modell im Hub teilen', 'augment-analyze': 'Augmentation: Analyse', 'augment-generate': 'Augmentation: Bilder erzeugen', prepare: 'Videos vorbereiten', 'active-learning': 'Datensatz erweitern', 'independent-validation': 'Unabhängigen Test vorbereiten', 'simulate-ball-tracking': 'Balltracking-Simulation', 'import-model': 'Modell importieren', 'import-onnx': 'ONNX-Modell importieren', 'import-labels': 'Labels importieren', setup: 'ML einrichten', 'gpu-test': 'Grafikkarte testen', 'gpu-diagnose': 'Grafikkarte diagnostizieren', train: 'Lokal trainieren', 'export-coreml': 'Apple-Modell exportieren', 'export-onnx': 'CPU-Modell exportieren', 'export-reco': 'Für Reco exportieren', 'refine-boxes': 'Boxen verfeinern', 'package-model': 'Austauschpaket erstellen', 'combine-models': 'Modelle kombinieren', benchmark: 'Modellvergleich', 'activate-model': 'Modell aktivieren', 'rename-model': 'Modell umbenennen', 'delete-model': 'Modell löschen', 'export-dataset': 'Datensatz exportieren', 'download-models': 'Modelle herunterladen', 'consistency-check': 'Konsistenz prüfen', 'consistency-suggest': 'Vorschläge berechnen' },
    fallbackTitle: 'Vorgang läuft', step: (index, count, label) => `Schritt ${index}/${count}: ${label}`,
    probe: (index, count) => `Prüfe Video ${index} von ${count}`, video: (index, count) => `Video ${index} von ${count}`, frames: (done, target) => `${done} von ${target} Bildern`,
    elapsed: (value) => `Läuft seit ${value}`, remaining: (value) => `noch etwa ${value}`, queued: (count) => count === 1 ? 'Danach wartet 1 weiterer Vorgang.' : `Danach warten ${count} weitere Vorgänge.`,
    cancel: 'Abbrechen', cancelling: 'Wird abgebrochen …', confirmCancel: 'Diesen Vorgang wirklich abbrechen? Halbfertige Dateien werden entfernt, das Projekt bleibt unverändert.',
    confirmCancelTraining: 'Training wirklich abbrechen? Der zuletzt gespeicherte Checkpoint bleibt erhalten; ein neues Training setzt dort fort.',
    minimize: 'Minimieren', restore: 'Fortschritt anzeigen', close: 'Schließen', done: 'Fertig', failed: 'Fehlgeschlagen', cancelled: 'Abgebrochen', working: 'Bitte warten …',
    simAsk: 'Simulation abbrechen? Die Bilder, in denen der Ball schon gesucht wurde, kannst du als kürzere Simulation behalten.', simAskEarly: 'Simulation abbrechen? Bisher ist noch kein Bild ausgewertet; die Bilder dieses Laufs werden gelöscht.', simKeep: 'Abbrechen, Ausgewertetes behalten', simDelete: 'Abbrechen und Bilder löschen', simContinue: 'Weiter simulieren', trainAsk: 'Training abbrechen? Das bisher beste Modell wird geprüft und ins Modell-Archiv übernommen; das dauert einige Minuten.', trainAskBatch: 'Batch-Training abbrechen? Das bisher beste Modell des laufenden Modells wird geprüft und ins Modell-Archiv übernommen; noch nicht gestartete Modelle werden übersprungen.', trainKeep: 'Abbrechen, bestes Modell behalten', trainDiscard: 'Abbrechen, nichts übernehmen', trainContinue: 'Weiter trainieren',
  },
  en: {
    titles: { 'add-videos': 'Add videos', 'reco-view': 'Ball tracking as in Reco', 'share-prepare': 'Removing everything personal', 'hard-cases': 'Finding tricky images', 'adopt-hard-cases': 'Adding tricky images', 'more-images': 'Get more images', 'ml-labeling': 'Labeling', 'train-batch': 'Batch training', 'hub-install': 'Load a model from the hub', 'hub-share': 'Share a model in the hub', 'augment-analyze': 'Augmentation: analysis', 'augment-generate': 'Augmentation: generating images', prepare: 'Preparing videos', 'active-learning': 'Extending the dataset', 'independent-validation': 'Preparing an independent test', 'simulate-ball-tracking': 'Ball-tracking simulation', 'import-model': 'Importing a model', 'import-onnx': 'Importing an ONNX model', 'import-labels': 'Importing labels', setup: 'Setting up ML', 'gpu-test': 'Testing the graphics card', 'gpu-diagnose': 'Diagnosing the graphics card', train: 'Training locally', 'export-coreml': 'Exporting the Apple model', 'export-onnx': 'Exporting the CPU model', 'export-reco': 'Exporting for Reco', 'refine-boxes': 'Refining boxes', 'package-model': 'Creating an exchange package', 'combine-models': 'Combining models', benchmark: 'Model comparison', 'activate-model': 'Activating a model', 'rename-model': 'Renaming a model', 'delete-model': 'Deleting a model', 'export-dataset': 'Exporting the dataset', 'download-models': 'Downloading models', 'consistency-check': 'Checking consistency', 'consistency-suggest': 'Computing suggestions' },
    fallbackTitle: 'Operation running', step: (index, count, label) => `Step ${index}/${count}: ${label}`,
    probe: (index, count) => `Checking video ${index} of ${count}`, video: (index, count) => `Video ${index} of ${count}`, frames: (done, target) => `${done} of ${target} images`,
    elapsed: (value) => `Running for ${value}`, remaining: (value) => `about ${value} left`, queued: (count) => count === 1 ? '1 more operation is waiting.' : `${count} more operations are waiting.`,
    cancel: 'Cancel', cancelling: 'Cancelling …', confirmCancel: 'Really cancel this operation? Half-written files are removed; the project stays unchanged.',
    confirmCancelTraining: 'Really cancel training? The last saved checkpoint is kept; a new training run continues from there.',
    minimize: 'Minimize', restore: 'Show progress', close: 'Close', done: 'Done', failed: 'Failed', cancelled: 'Cancelled', working: 'Please wait …',
    simAsk: 'Cancel the simulation? You can keep the images in which the ball has already been looked for, as a shorter simulation.', simAskEarly: 'Cancel the simulation? No image has been analysed yet; the images of this run are deleted.', simKeep: 'Cancel, keep what is analysed', simDelete: 'Cancel and delete the images', simContinue: 'Keep simulating', trainAsk: 'Cancel training? The best model so far is tested and added to the model library; this takes a few minutes.', trainAskBatch: 'Cancel batch training? The best state of the running model is tested and added to the model library; models that have not started are skipped.', trainKeep: 'Cancel, keep the best model', trainDiscard: 'Cancel, keep nothing', trainContinue: 'Keep training',
  },
  es: {
    titles: { 'add-videos': 'Añadir vídeos', 'reco-view': 'Seguimiento del balón como en Reco', 'share-prepare': 'Eliminando los datos personales', 'hard-cases': 'Buscando imágenes difíciles', 'adopt-hard-cases': 'Añadiendo imágenes difíciles', 'more-images': 'Obtener más imágenes', 'ml-labeling': 'Etiquetado', 'train-batch': 'Entrenamiento por lotes', 'hub-install': 'Cargar un modelo del hub', 'hub-share': 'Compartir un modelo en el hub', 'augment-analyze': 'Augmentation: análisis', 'augment-generate': 'Augmentation: generando imágenes', prepare: 'Preparando vídeos', 'active-learning': 'Ampliando el conjunto de datos', 'independent-validation': 'Preparando una prueba independiente', 'simulate-ball-tracking': 'Simulación de seguimiento del balón', 'import-model': 'Importando un modelo', 'import-onnx': 'Importando un modelo ONNX', 'import-labels': 'Importando etiquetas', setup: 'Configurando ML', 'gpu-test': 'Probando la gráfica', 'gpu-diagnose': 'Diagnosticando la gráfica', train: 'Entrenando localmente', 'export-coreml': 'Exportando el modelo Apple', 'export-onnx': 'Exportando el modelo CPU', 'export-reco': 'Exportando para Reco', 'refine-boxes': 'Refinando cuadros', 'package-model': 'Creando un paquete de intercambio', 'combine-models': 'Combinando modelos', benchmark: 'Comparación de modelos', 'activate-model': 'Activando un modelo', 'rename-model': 'Renombrando un modelo', 'delete-model': 'Eliminando un modelo', 'export-dataset': 'Exportando el conjunto de datos', 'download-models': 'Descargando modelos', 'consistency-check': 'Comprobando coherencia', 'consistency-suggest': 'Calculando sugerencias' },
    fallbackTitle: 'Operación en curso', step: (index, count, label) => `Paso ${index}/${count}: ${label}`,
    probe: (index, count) => `Comprobando vídeo ${index} de ${count}`, video: (index, count) => `Vídeo ${index} de ${count}`, frames: (done, target) => `${done} de ${target} imágenes`,
    elapsed: (value) => `En curso desde hace ${value}`, remaining: (value) => `quedan unos ${value}`, queued: (count) => count === 1 ? 'Espera 1 operación más.' : `Esperan ${count} operaciones más.`,
    cancel: 'Cancelar', cancelling: 'Cancelando …', confirmCancel: '¿Cancelar esta operación? Los archivos a medio escribir se eliminan; el proyecto no cambia.',
    confirmCancelTraining: '¿Cancelar el entrenamiento? Se conserva el último checkpoint guardado; un nuevo entrenamiento continúa desde ahí.',
    minimize: 'Minimizar', restore: 'Mostrar progreso', close: 'Cerrar', done: 'Listo', failed: 'Error', cancelled: 'Cancelado', working: 'Espera …',
    simAsk: '¿Cancelar la simulación? Puedes conservar las imágenes en las que ya se buscó el balón, como una simulación más corta.', simAskEarly: '¿Cancelar la simulación? Aún no se ha analizado ninguna imagen; se eliminan las imágenes de esta ejecución.', simKeep: 'Cancelar y conservar lo analizado', simDelete: 'Cancelar y eliminar las imágenes', simContinue: 'Seguir simulando', trainAsk: '¿Cancelar el entrenamiento? El mejor modelo hasta ahora se prueba y se añade a la biblioteca de modelos; tarda unos minutos.', trainAskBatch: '¿Cancelar el entrenamiento por lotes? El mejor estado del modelo en curso se prueba y se añade a la biblioteca; los modelos aún no iniciados se omiten.', trainKeep: 'Cancelar y conservar el mejor modelo', trainDiscard: 'Cancelar sin conservar nada', trainContinue: 'Seguir entrenando',
  },
  fr: {
    titles: { 'add-videos': 'Ajouter des vidéos', 'reco-view': 'Suivi du ballon comme dans Reco', 'share-prepare': 'Suppression des données personnelles', 'hard-cases': 'Recherche d’images difficiles', 'adopt-hard-cases': 'Ajout des images difficiles', 'more-images': 'Plus d’images', 'ml-labeling': 'Annotation', 'train-batch': 'Entraînement par lots', 'hub-install': 'Charger un modèle du hub', 'hub-share': 'Partager un modèle dans le hub', 'augment-analyze': 'Augmentation : analyse', 'augment-generate': 'Augmentation : génération des images', prepare: 'Préparation des vidéos', 'active-learning': 'Extension du jeu de données', 'independent-validation': 'Préparation d’un test indépendant', 'simulate-ball-tracking': 'Simulation de suivi du ballon', 'import-model': 'Import d’un modèle', 'import-onnx': 'Import d’un modèle ONNX', 'import-labels': 'Import des annotations', setup: 'Configuration du ML', 'gpu-test': 'Test de la carte graphique', 'gpu-diagnose': 'Diagnostic de la carte graphique', train: 'Entraînement local', 'export-coreml': 'Export du modèle Apple', 'export-onnx': 'Export du modèle CPU', 'export-reco': 'Export pour Reco', 'refine-boxes': 'Affinage des boîtes', 'package-model': 'Création d’un paquet d’échange', 'combine-models': 'Combinaison de modèles', benchmark: 'Comparaison des modèles', 'activate-model': 'Activation d’un modèle', 'rename-model': 'Renommage d’un modèle', 'delete-model': 'Suppression d’un modèle', 'export-dataset': 'Export du jeu de données', 'download-models': 'Téléchargement des modèles', 'consistency-check': 'Vérification de la cohérence', 'consistency-suggest': 'Calcul des suggestions' },
    fallbackTitle: 'Opération en cours', step: (index, count, label) => `Étape ${index}/${count} : ${label}`,
    probe: (index, count) => `Vérification de la vidéo ${index} sur ${count}`, video: (index, count) => `Vidéo ${index} sur ${count}`, frames: (done, target) => `${done} images sur ${target}`,
    elapsed: (value) => `En cours depuis ${value}`, remaining: (value) => `encore environ ${value}`, queued: (count) => count === 1 ? '1 autre opération attend.' : `${count} autres opérations attendent.`,
    cancel: 'Annuler', cancelling: 'Annulation …', confirmCancel: 'Vraiment annuler cette opération ? Les fichiers incomplets sont supprimés ; le projet reste inchangé.',
    confirmCancelTraining: 'Vraiment annuler l’entraînement ? Le dernier checkpoint enregistré est conservé ; un nouvel entraînement reprend à partir de là.',
    minimize: 'Réduire', restore: 'Afficher la progression', close: 'Fermer', done: 'Terminé', failed: 'Échec', cancelled: 'Annulé', working: 'Veuillez patienter …',
    simAsk: 'Annuler la simulation ? Vous pouvez garder les images dans lesquelles le ballon a déjà été cherché, comme simulation plus courte.', simAskEarly: 'Annuler la simulation ? Aucune image n’est encore analysée ; les images de cette exécution sont supprimées.', simKeep: 'Annuler et garder l’analyse', simDelete: 'Annuler et supprimer les images', simContinue: 'Continuer la simulation', trainAsk: 'Annuler l’entraînement ? Le meilleur modèle jusqu’ici est testé et ajouté à la bibliothèque de modèles ; cela prend quelques minutes.', trainAskBatch: 'Annuler l’entraînement par lots ? Le meilleur état du modèle en cours est testé et ajouté à la bibliothèque ; les modèles pas encore lancés sont ignorés.', trainKeep: 'Annuler et garder le meilleur modèle', trainDiscard: 'Annuler sans rien garder', trainContinue: 'Continuer l’entraînement',
  },
};

export function formatDuration(seconds: number): string {
  const total = Math.max(0, Math.round(seconds));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const rest = total % 60;
  return hours ? `${hours}:${String(minutes).padStart(2, '0')}:${String(rest).padStart(2, '0')}` : `${minutes}:${String(rest).padStart(2, '0')}`;
}

/** Progress window for every long operation: live via server-sent events, cancellable, minimizable. */
export function JobDialog({ api, language, fallback, cancel, onJobEnded, renderResult, cancelSimulation, cancelTraining }: Props) {
  const t = text[language];
  const [live, setLive] = useState<Jobs | null>(null);
  const [minimizedJob, setMinimizedJob] = useState<string | null>(null);
  const [cancelRequested, setCancelRequested] = useState<string | null>(null);
  // The job whose cancel is waiting for the keep / delete answer (tracking simulation only).
  const [simulationAsk, setSimulationAsk] = useState<string | null>(null);
  // The training whose cancel is waiting for the keep / discard answer.
  const [trainingAsk, setTrainingAsk] = useState<string | null>(null);
  const [shownJobs, setShownJobs] = useState<Set<string>>(new Set());
  const [finishedJob, setFinishedJob] = useState<Job | null>(null);
  const [, setTick] = useState(0);
  const lastCurrent = useRef<string | null>(null);

  useEffect(() => {
    if (typeof EventSource === 'undefined') return undefined;
    const source = new EventSource(`${api}/api/events`);
    source.addEventListener('jobs', (event) => {
      try { setLive(JSON.parse((event as MessageEvent).data) as Jobs); } catch { /* ignore a malformed event */ }
    });
    source.onerror = () => setLive(null); // the browser reconnects by itself; the poll covers the gap
    return () => source.close();
  }, [api]);

  const jobs = live ?? fallback ?? { current: null, queue: [], recent: [] };
  const current = jobs.current;

  useEffect(() => {
    if (!current) return undefined;
    const timer = window.setInterval(() => setTick((value) => value + 1), 1000);
    return () => window.clearInterval(timer);
  }, [current?.id]);

  // Notice the end of a job: reload project data, and keep the window open for errors,
  // cancels and results of jobs the user was already watching.
  useEffect(() => {
    const previous = lastCurrent.current;
    lastCurrent.current = current?.id ?? null;
    if (!previous || previous === current?.id) return;
    const ended = jobs.recent.find((job) => job.id === previous);
    if (!ended) return;
    onJobEnded?.(ended);
    setCancelRequested(null);
    if (ended.status === 'failed' || (shownJobs.has(ended.id) && (ended.status === 'cancelled' || ended.result))) setFinishedJob(ended);
  }, [current?.id, jobs.recent]); // eslint-disable-line react-hooks/exhaustive-deps

  // startedAt is the worker's clock (same machine); recomputed every second by the tick above.
  const elapsed = current ? (current.startedAt ? Math.max(Date.now() / 1000 - current.startedAt, current.elapsedSeconds ?? 0) : current.elapsedSeconds ?? 0) : 0;
  const visible = !!current && (elapsed >= SHOW_AFTER_SECONDS || current.status === 'cancelling' || shownJobs.has(current.id));
  useEffect(() => {
    if (visible && current && !shownJobs.has(current.id)) setShownJobs((set) => new Set(set).add(current.id));
  }, [visible, current?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const title = (job: Job) => t.titles[job.type] ?? t.fallbackTitle;

  async function answerSimulation(job: Job, keep: boolean) {
    setSimulationAsk(null);
    setCancelRequested(job.id);
    try { await cancelSimulation?.(keep); } catch { setCancelRequested(null); }
  }

  async function answerTraining(job: Job, keep: boolean) {
    setTrainingAsk(null);
    setCancelRequested(job.id);
    try { await cancelTraining?.(keep); } catch { setCancelRequested(null); }
  }

  async function requestCancel(job: Job) {
    if (job.type === 'simulate-ball-tracking' && cancelSimulation) { setSimulationAsk(job.id); return; }
    if ((job.type === 'train' || job.type === 'train-batch') && cancelTraining) { setTrainingAsk(job.id); return; }
    if (!window.confirm(job.type === 'train' || job.type === 'train-batch' ? t.confirmCancelTraining : t.confirmCancel)) return;
    setCancelRequested(job.id);
    try { await cancel(job.id); } catch { setCancelRequested(null); }
  }

  if (finishedJob && !current) {
    const statusText = finishedJob.status === 'failed' ? t.failed : finishedJob.status === 'cancelled' ? t.cancelled : t.done;
    return <div className="walkthrough-backdrop" role="presentation"><section className="progress-dialog" role="dialog" aria-modal="true" aria-labelledby="job-title">
      <h2 id="job-title">{title(finishedJob)} · {statusText}</h2>
      {finishedJob.status === 'failed'
        ? <pre className="progress-dialog-error">{finishedJob.error || finishedJob.message}</pre>
        : finishedJob.message && <p className="progress-dialog-message">{finishedJob.message}</p>}
      {renderResult?.(finishedJob, () => setFinishedJob(null))}
      <div className="onnx-actions"><button data-hint={hintText[language].closeJob} type="button" className="primary-button" onClick={() => setFinishedJob(null)}>{t.close}</button></div>
    </section></div>;
  }

  if (!current || !visible) return null;

  const progress = typeof current.progress === 'number' ? Math.min(Math.max(current.progress, 0), 1) : null;
  const detail = current.detail;
  const cancelling = current.status === 'cancelling' || cancelRequested === current.id;
  // While a cancelled training files its best model, its messages say what happens.
  const isTraining = current.type === 'train' || current.type === 'train-batch';
  const percent = progress === null ? null : Math.round(progress * 100);
  const remaining = progress !== null && progress > 0.03 && progress < 1 ? elapsed * (1 - progress) / progress : null;

  if (minimizedJob === current.id) {
    return <button data-hint={hintText[language].restore} type="button" className="job-chip" onClick={() => setMinimizedJob(null)}>
      <span className={`job-chip-bar${progress === null ? ' indeterminate' : ''}`}><span style={progress === null ? undefined : { width: `${Math.max(progress, 0.02) * 100}%` }} /></span>
      {title(current)}{percent !== null ? ` · ${percent} %` : ''}
    </button>;
  }

  return <div className="walkthrough-backdrop" role="presentation"><section className="progress-dialog" role="dialog" aria-modal="true" aria-labelledby="job-title">
    <div className="progress-dialog-head"><h2 id="job-title">{title(current)}</h2><button data-hint={hintText[language].minimize} type="button" className="tool-button" onClick={() => setMinimizedJob(current.id)} aria-label={t.minimize}>–</button></div>
    {current.stage && <p className="progress-dialog-stage">{t.step(current.stage.index, current.stage.count, current.stage.label)}</p>}
    {detail
      ? <p className="progress-dialog-video"><strong>{detail.phase === 'probe' ? t.probe(detail.videoIndex, detail.videoCount) : t.video(detail.videoIndex, detail.videoCount)}</strong><span>{detail.videoName}</span></p>
      : <p className="progress-dialog-message">{cancelling && !(isTraining && current.message) ? t.cancelling : current.message || t.working}</p>}
    <div className={`progress-dialog-bar${progress === null ? ' indeterminate' : ''}`} role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent ?? undefined}>
      <span style={progress === null ? undefined : { width: `${Math.max(progress, 0.02) * 100}%` }} />
    </div>
    <div className="progress-dialog-facts">
      {percent !== null && <span>{percent} %</span>}
      {detail?.phase === 'extract' && <span>{t.frames(detail.framesDone, detail.framesTarget)}</span>}
      <span>{t.elapsed(formatDuration(elapsed))}{remaining !== null ? ` · ${t.remaining(formatDuration(remaining))}` : ''}</span>
    </div>
    {jobs.queue.length > 0 && <small>{t.queued(jobs.queue.length)}</small>}
    {trainingAsk === current.id && !cancelling
      ? <>
        <p className="progress-dialog-message">{current.type === 'train-batch' ? t.trainAskBatch : t.trainAsk}</p>
        <div className="onnx-actions">
          <button data-hint={hintText[language].trainingCancelContinue} type="button" className="secondary-button" onClick={() => setTrainingAsk(null)}>{t.trainContinue}</button>
          <button data-hint={hintText[language].trainingCancelDiscard} type="button" className="secondary-button" onClick={() => void answerTraining(current, false)}>{t.trainDiscard}</button>
          <button data-hint={hintText[language].trainingCancelKeep} type="button" className="primary-button" autoFocus onClick={() => void answerTraining(current, true)}>{t.trainKeep}</button>
        </div>
      </>
      : simulationAsk === current.id && !cancelling
      ? <>
        <p className="progress-dialog-message">{(current.stage?.index ?? 0) >= 3 ? t.simAsk : t.simAskEarly}</p>
        <div className="onnx-actions">
          <button data-hint={hintText[language].simulationCancelContinue} type="button" className="secondary-button" onClick={() => setSimulationAsk(null)}>{t.simContinue}</button>
          <button data-hint={hintText[language].simulationCancelDelete} type="button" className="secondary-button" onClick={() => void answerSimulation(current, false)}>{t.simDelete}</button>
          {(current.stage?.index ?? 0) >= 3 && <button data-hint={hintText[language].simulationCancelKeep} type="button" className="primary-button" onClick={() => void answerSimulation(current, true)}>{t.simKeep}</button>}
        </div>
      </>
      : <div className="onnx-actions">
        {current.cancellable && <button data-hint={hintText[language].cancelJob} type="button" className="secondary-button" disabled={cancelling} onClick={() => void requestCancel(current)}>{cancelling ? t.cancelling : t.cancel}</button>}
      </div>}
  </section></div>;
}
