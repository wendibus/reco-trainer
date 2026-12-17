import { useCallback, useEffect, useRef, useState } from 'react';
import BenchmarkPanel from './BenchmarkPanel';
import BallTrackingPlayer from './BallTrackingPlayer';
import FieldGeometryEditor, { type FieldGeometry } from './FieldGeometryEditor';
import { extraText } from './extraText';
import { editorText } from './editorText';
import { JobDialog, jobTitle, type Job, type Jobs } from './JobDialog';
import { ClassDots, FrameFilters, adoptLabel, expectedClasses, incompleteFrameIds, loadRefine, refineFrames, saveRefine, type FrameRefine } from './FrameFilters';
import { SplitFilter, VideoRoles, filterFrames, hasPendingAuto, roleOf, splitText, type SplitFilterValue, type SplitPreview } from './SplitView';
import GpuDialogs, { gpuText, type GpuInfo } from './GpuDialogs';
import { rocmText, type RocmStatus } from './amdTraining';
import { ExportDialog, ExportResult, type RegistryModel } from './ExportDialog';
import { AdvancedOptions, DEFAULT_ADVANCED, type AdvancedSettings, type TierInfo } from './AdvancedOptions';
import { ConsistencyDialog, ConsistencyResult } from './ConsistencyDialog';
import { HintLayer } from './HintLayer';
import { hintText } from './hints';
import { BatchReportPanel, TrainDialog, type TrainRequest } from './TrainDialog';
import FieldOfferDialog from './FieldOfferDialog';
import { HubDialog, HubShareDialog, hubLabels } from './ModelHub';
import { AugmentationStudio } from './AugmentationStudio';
import { MAX_ZOOM, MIN_ZOOM, clampZoom, screenPixels, steppedZoom, viewBox as frameViewBox, wheelFactor, zoomAt, zoomLabel, type Point, type Size, type View } from './viewport';
import WhatsNew, { whatsNewFor } from './WhatsNew';
import RecoExportDialog, { recoExportText } from './RecoExportDialog';
import ConsistencyReview, { consistencyProposal, reviewListText, type ReviewAnnotation } from './ConsistencyReview';
import { BETA_UPDATES_KEY, LAST_BETA_KEY, RELEASE_CHANNEL, betaIsOver, channelText, isNewerVersion, pickRelease, versionOf, type GithubRelease } from './updateChannel';

type Platform = 'mac' | 'windows' | 'linux';
type Language = 'de' | 'en' | 'es' | 'fr';
type Sport = 'basketball' | 'football' | 'futsal' | 'handball' | 'hockey' | 'rugby' | 'lacrosse' | 'american_football';
type ToolMode = 'select' | 'draw' | 'pan';
type Handle = 'nw' | 'ne' | 'sw' | 'se';
type ModelSize = 'nano' | 'small' | 'medium' | 'large';

type LocalAnnotation = { id: string; category: string; x: number; y: number; width: number; height: number; source: string; confidence?: number | null };
type LocalFrame = { id: string; relativePath: string; videoID?: string; videoName: string; timestamp: number; width: number; height: number; annotations: LocalAnnotation[]; reviewStatus?: 'candidate' | 'reviewed'; emptyConfirmed?: boolean; heldOut?: boolean; reviewFlags?: string[]; vlmCheck?: { comment?: string; missing?: number; duplicates?: number; model?: string }; consistencySuggestion?: { add?: Array<Omit<LocalAnnotation, 'id' | 'source'>>; source?: string } };
type TrainingResult = { completedAt: string; model: string; device: string; epochsRequested: number; frameCount: number; annotatedFrames: number; annotationCount: number; classes: string[]; splits: Record<string, number>; independentTest: boolean; checkpoint?: string | null; continuedFrom?: string | null; validationMetrics?: Record<string, number> };
type PerClassBenchmarkMetrics = { groundTruth: number; predictions: number; truePositives: number; falsePositives: number; falseNegatives: number; precision: number; recall: number; f1: number; ap50: number; meanIoU: number };
type BenchmarkMetrics = { qualityScore: number; mAP50: number; precision: number; recall: number; f1: number; meanIoU: number; truePositives: number; falsePositives: number; falseNegatives: number; perClass?: Record<string, PerClassBenchmarkMetrics> };
type SimulationState = { id?: string; fps: number; frames: Array<{ file: string; timestamp: number; width: number; height: number; ball: { x: number; y: number; confidence: number } | null }>; slot?: 'a' | 'b'; video?: string; model?: string; package?: string | null; threshold?: number };
type BenchmarkReport = { createdAt?: string; runID?: string; datasetID?: string; matchesGroundTruth?: boolean; frameCount: number; annotationCount: number; modelCount: number; successfulModelCount: number; threshold: number; device: string; rankingMethod: string; classes: string[]; results: Array<{ rank?: number | null; packageID: string; modelSize?: string; status: string; metrics?: BenchmarkMetrics; meanLatencyMs?: number; error?: string }> };
type WorkerStatus = {
  hubUploadReady?: boolean;
  connected: boolean; selectedFolder: string | null; folderName: string | null; folderEmpty?: boolean; sport?: Sport | null; operation: string; progress: number;
  framesPerVideo?: number;
  platform?: string; projectRoot?: string | null; fieldGeometry?: FieldGeometry | null; fieldGeometries?: Record<string, FieldGeometry>;
  message: string; busy: boolean; error: string | null; frames: LocalFrame[]; log: string;
  detail?: Job['detail'];
  cancellable?: boolean;
  stage?: { index: number; count: number; label: string } | null;
  jobs?: Jobs;
  modelRegistry?: RegistryModel[];
  hardwareTier?: TierInfo;
  gpu?: GpuInfo;
  rocm?: RocmStatus | null;
  mlReady?: boolean;
  splits?: SplitPreview | null;
  videoRoles?: Record<string, string>;
  stats?: { frameCount: number; candidateCount?: number; annotatedFrames: number; unconfirmedEmpty?: number; annotationCount: number; automaticCount: number; classes: string[] };
  hardware?: { machine: string; cpuCores: number; memoryGB: number | null; accelerator: { kind: 'apple-gpu' | 'cuda' | 'cpu-no-cuda' | 'cpu-directml' | 'rocm-directml' | 'cuda-pending' | 'cpu'; gpuName?: string | null } };
  lastTraining?: TrainingResult | null;
  trainingHistory?: TrainingResult[];
  modelLibrary?: { packages: Array<{ packageID: string; displayName?: string; createdAt?: string; sport: Sport; modelSize: ModelSize; classes: string[]; description?: string; source?: string; statistics?: Record<string, number>; validationMetrics?: Record<string, number>; testMetrics?: Record<string, number>; validationScore?: number; testScore?: number; isActive?: boolean; isBest?: boolean }>; activePackageID: string | null; bestPackageID?: string | null };
  benchmark?: { groundTruth?: { createdAt?: string; datasetID?: string; sport?: string; frameCount: number; annotationCount: number; classes: string[] } | null; latest?: BenchmarkReport | null };
  simulation?: SimulationState | null;
  simulationB?: SimulationState | null;
};
type Gesture =
  | { type: 'draw'; pointerId: number; startX: number; startY: number; x: number; y: number; width: number; height: number }
  | { type: 'move'; pointerId: number; annotation: LocalAnnotation; startX: number; startY: number; current: LocalAnnotation }
  | { type: 'resize'; pointerId: number; annotation: LocalAnnotation; handle: Handle; current: LocalAnnotation }
  | { type: 'pan'; pointerId: number; startClientX: number; startClientY: number; startPanX: number; startPanY: number };

// In the packaged app the worker serves this interface itself, so the API lives on the page's own origin.
// Only the Vite dev server (npm run dev) talks to the worker on its default port.
const DEFAULT_API = import.meta.env.DEV ? 'http://127.0.0.1:8766' : window.location.origin;
// Single source of truth for this web UI's own version - bump alongside
// VERSION in cross-platform/scripts/package-platforms.sh at every release.
// Compared against GitHub's latest release tag to power the update banner.
const CURRENT_VERSION = '0.38.6';
const WHATS_NEW_SEEN_KEY = 'reco-whats-new-seen-v1';
// One clearly different colour per class, so boxes can be told apart at a glance.
// Auto-label suggestions are dashed (not recoloured), so the colour always means the class.
const CATEGORY_COLORS: Record<string, string> = {
  ball: '#e5262d', puck: '#e5262d', player: '#1e6bff', referee: '#8b5a2b', goalkeeper: '#12a150',
  goal: '#9b3fe6', goalpost: '#9b3fe6', hoop: '#f07818',
};
const categoryColor = (category: string) => CATEGORY_COLORS[category] ?? '#5b6475';
const LATEST_RELEASE_API = 'https://api.github.com/repos/wendibus/reco-trainer/releases/latest';
const LATEST_RELEASE_PAGE = 'https://github.com/wendibus/reco-trainer/releases/latest';
const ALL_RELEASES_API = 'https://api.github.com/repos/wendibus/reco-trainer/releases?per_page=30';
const DISMISSED_UPDATE_KEY = 'reco-dismissed-update-version-v1';

const cloneAnnotations = (items: LocalAnnotation[]) => items.map((item) => ({ ...item }));
const clamp = (value: number, minimum: number, maximum: number) => Math.min(maximum, Math.max(minimum, value));
const frameCopy = {
  de: { empty: 'Bild ist leer', emptyDone: 'Leer bestätigt', unconfirmed: 'ohne Boxen, nicht im Training', count: 'Bilder je Video', countHint: 'Jedes Video liefert bis zu dieser Anzahl', remove: 'Bild aus Training entfernen', confirm: 'Dieses extrahierte Bild aus dem Training entfernen? Das Quellvideo bleibt unverändert.' },
  en: { empty: 'Image is empty', emptyDone: 'Confirmed empty', unconfirmed: 'without boxes, not in training', count: 'Images per video', countHint: 'Each video contributes up to this many images', remove: 'Remove image from training', confirm: 'Remove this extracted image from training? The source video remains unchanged.' },
  es: { empty: 'La imagen está vacía', emptyDone: 'Vacía confirmada', unconfirmed: 'sin cuadros, fuera del entrenamiento', count: 'Imágenes por vídeo', countHint: 'Cada vídeo aporta como máximo esta cantidad', remove: 'Quitar imagen del entrenamiento', confirm: '¿Quitar esta imagen extraída del entrenamiento? El vídeo original no se modifica.' },
  fr: { empty: 'L’image est vide', emptyDone: 'Vide confirmée', unconfirmed: 'sans boîtes, hors entraînement', count: 'Images par vidéo', countHint: 'Chaque vidéo fournit au maximum ce nombre d’images', remove: 'Retirer l’image de l’entraînement', confirm: 'Retirer cette image extraite de l’entraînement ? La vidéo source reste inchangée.' },
};
const activeCopy = {
  de: { title: 'Datensatz erweitern', nextStep: 'Nächster Schritt: Neue Videos prüfen, damit das Modell dazulernt.', start: 'Neue Videos prüfen', detail: 'Getrennter Ordner · nutzt „Bilder je Video“ (max. 500) · alles bleibt lokal.', queue: 'Prüfkandidaten', ball: 'Ball', noBall: 'Kein Ball', correct: 'Box korrigieren', skip: 'Überspringen', hint: 'Nur bestätigte Bilder gelangen ins Training. Das Quellvideo bleibt unverändert.', needsBox: 'Falls der Ball stimmt, Box prüfen oder korrigieren.', independentTitle: 'Unabhängiger Modelltest', independentStart: 'Unabhängiger Modelltest', independentDetail: 'Videoordner prüfen, der nie zum Training verwendet wurde - nötig, um den Modellvergleich ehrlich zu testen.', independentQueue: 'unabhängige Prüfkandidaten', independentReview: 'Unabhängiges Testbild prüfen', independentHint: 'Boxen oben direkt anklicken, verschieben, umbenennen oder löschen. Danach übernehmen.', independentConfirm: 'Übernehmen' },
  en: { title: 'Expand dataset', nextStep: 'Next step: review new videos so the model keeps learning.', start: 'Review new videos', detail: 'Separate folder · uses “Images per video” (max. 500) · entirely local.', queue: 'Review candidates', ball: 'Ball', noBall: 'No ball', correct: 'Correct box', skip: 'Skip', hint: 'Only confirmed images enter training. Source videos remain unchanged.', needsBox: 'If this is a ball, review or correct its box.', independentTitle: 'Independent model test', independentStart: 'Independent model test', independentDetail: 'Review a video folder that was never used for training - needed for an honest model comparison.', independentQueue: 'independent review candidates', independentReview: 'Review independent test image', independentHint: 'Click, move, relabel, or delete boxes directly above. Then confirm.', independentConfirm: 'Confirm' },
  es: { title: 'Ampliar conjunto', nextStep: 'Siguiente paso: revisa vídeos nuevos para que el modelo siga aprendiendo.', start: 'Revisar vídeos nuevos', detail: 'Carpeta separada · usa «Imágenes por vídeo» (máx. 500) · todo local.', queue: 'Candidatos', ball: 'Balón', noBall: 'No es balón', correct: 'Corregir cuadro', skip: 'Omitir', hint: 'Solo las imágenes confirmadas pasan al entrenamiento. Los vídeos originales no cambian.', needsBox: 'Si es un balón, revisa o corrige el cuadro.', independentTitle: 'Prueba de modelo independiente', independentStart: 'Prueba de modelo independiente', independentDetail: 'Revisa una carpeta de vídeos que nunca se usó para entrenar - necesario para una comparación honesta.', independentQueue: 'candidatos independientes', independentReview: 'Revisar imagen de prueba independiente', independentHint: 'Haz clic, mueve, renombra o elimina los cuadros arriba. Luego confirma.', independentConfirm: 'Confirmar' },
  fr: { title: 'Étendre le jeu', nextStep: 'Étape suivante : vérifier de nouvelles vidéos pour que le modèle continue d’apprendre.', start: 'Vérifier de nouvelles vidéos', detail: 'Dossier séparé · utilise « Images par vidéo » (max. 500) · tout reste local.', queue: 'Candidats', ball: 'Ballon', noBall: 'Pas de ballon', correct: 'Corriger la boîte', skip: 'Ignorer', hint: 'Seules les images confirmées entrent dans l’entraînement. Les vidéos sources restent inchangées.', needsBox: 'Si c’est un ballon, vérifiez ou corrigez sa boîte.', independentTitle: 'Test de modèle indépendant', independentStart: 'Test de modèle indépendant', independentDetail: 'Vérifiez un dossier vidéo jamais utilisé pour l’entraînement - nécessaire pour une comparaison honnête.', independentQueue: 'candidats indépendants', independentReview: 'Vérifier l’image de test indépendante', independentHint: 'Cliquez, déplacez, renommez ou supprimez les boîtes ci-dessus. Puis confirmez.', independentConfirm: 'Confirmer' },
};

const copy = {
  de: {
    preview: 'Lokales Training auf diesem Rechner', note: 'Videos, Frames und Modelle bleiben auf diesem Rechner', sport: 'Sportart', videos: 'Arbeitsordner', choose: 'Arbeitsordner auswählen', analyze: 'Arbeitsordner vorbereiten', refresh: 'Frames sicher aktualisieren', analyzing: 'Extrahiere echte Frames …', images: 'Trainingsbilder', annotate: 'Klasse', ball: 'Ball', puck: 'Puck', player: 'Spieler', goalkeeper: 'Torwart', referee: 'Schiedsrichter', goal: 'Tor', goalpost: 'Torpfosten', hoop: 'Korb', football: 'Fußball', americanFootball: 'American Football', select: 'Auswählen', draw: 'Neue Box', pan: 'Verschieben', undo: 'Rückgängig', redo: 'Wiederholen', remove: 'Löschen', accept: 'Auto übernehmen', reject: 'Auto verwerfen', reset: 'Ansicht zurücksetzen', drag: 'Mausrad zoomt zum Mauszeiger · Leertaste halten = verschieben · B = neue Box · 1–9 = Klasse · ←/→ = Bild', improve: 'Modell verbessern', setup: 'ML einrichten', cudaToggle: 'GPU-Beschleunigung (CUDA) automatisch einrichten', cudaToggleHint: 'Nur unter Windows mit NVIDIA-GPU relevant. Bei Problemen mit der CUDA-Installation hier ausschalten und erneut einrichten.', ensembleToggle: 'Zweites Modell zur Unsicherheits-Prüfung nutzen (langsamer)', ensembleToggleHint: 'Führt zusätzlich ein weiteres installiertes Modell aus und markiert Bilder, bei denen sich die Modelle uneinig sind, zur bevorzugten Prüfung.', flagDisagreement: 'Modelle uneinig', flagTemporalOutlier: 'Position weicht ab', freshStart: 'Von Grund auf neu trainieren', freshStartHint: 'Ignoriert für diesen Lauf jeden vorhandenen Checkpoint und startet garantiert vom Apache-Basismodell. Sinnvoll, wenn seit dem letzten Modell neue Kategorien dazugekommen sind.', epochs: 'Epochen', platformLabel: 'Plattform', languageLabel: 'Sprache', onboardingChoiceTitle: 'Wie möchtest du starten?', onboardingChoiceSubtitle: 'Beides zeigt denselben Ablauf - wähle, was dir lieber ist.', onboardingWatchVideo: 'Video ansehen', onboardingWatchVideoHint: 'Rund eine Minute, mit Untertiteln in deiner Sprache.', onboardingSteps: 'Schritt für Schritt', onboardingStepsHint: 'Zum eigenen Tempo durchklicken.', videoWalkthroughTitle: 'Reco Trainer - Ablauf', localHardware: 'Lokale Hardware', acceleratorAppleGpu: 'Apple-GPU · Metal/MPS', acceleratorCuda: (name?: string | null) => name ? `NVIDIA-GPU · CUDA (${name})` : 'NVIDIA-GPU · CUDA', acceleratorCpuNoCuda: 'CPU (PyTorch ohne CUDA-Unterstützung installiert)', acceleratorDirectml: (name?: string | null) => `Training auf der CPU · Erkennung auf ${name || 'der Grafikkarte'} (DirectML)`, acceleratorCudaPending: (name?: string | null) => name ? `NVIDIA-GPU erkannt (${name}) · ML noch nicht eingerichtet` : 'CPU', acceleratorCpu: 'CPU', testMap: 'Test-mAP', valMap: 'Val.-mAP', noMapYet: 'mAP –', packageDescriptionGeneric: 'Enthält nur Modellgewichte und zusammengefasste Trainingsmetadaten; keine Videos oder Bilder.', auto: 'Automatisch markieren', train: 'Lokal trainieren', export: 'Apple-Modell', share: 'Paket erstellen', importModel: 'Modell importieren', activeModel: 'Aktives Austauschmodell', noModel: 'Kein Austauschmodell aktiv', trustWarning: 'Nur Modellpakete aus einer vertrauenswürdigen Quelle importieren.', privacy: 'Lokal und privat', noFolder: 'Noch kein Ordner gewählt', folderReady: 'Ordner verbunden. Markierungen werden lokal gespeichert und vor Änderungen gesichert.', emptyFrames: 'Ordner wählen und Videos lokal vorbereiten.', localReady: 'lokal vorbereitet', offline: 'Lokaler Worker nicht erreichbar. Reco Trainer mit dem Starter neu öffnen.', confidence: 'Mindest-Sicherheit', marked: 'markierte Frames', boxes: 'Boxen', pending: 'Auto offen', noTraining: 'Noch kein abgeschlossenes Training', testGood: 'Unabhängiger Testsatz vorhanden', testWeak: 'Für einen unabhängigen Test werden mindestens drei Videos benötigt.', previewOnly: 'Oberflächenvorschau', validation: 'Validierung', help: 'Ablauf erklären', walkthroughTitle: 'So verbesserst du dein Reco-Modell', back: 'Zurück', next: 'Weiter', done: 'Loslegen', close: 'Schließen', step: 'Schritt', updateAvailable: (version: string) => `Neue Version ${version} verfügbar.`, updateDownload: 'Herunterladen', updateDismiss: 'Nicht jetzt',
    walkthrough: [
      ['Sportart wählen', 'Wähle zuerst die Sportart. Jede Sportart besitzt passende Objektklassen und eine getrennte Modellbibliothek.'],
      ['Arbeitsordner verbinden', 'Wähle den Ordner mit deinen Videos, Bildern oder Datensätzen. Die Dateien bleiben auf diesem Rechner und werden nicht hochgeladen.'],
      ['Trainingsbilder vorbereiten', 'Reco Trainer extrahiert lokal Frames aus Videos, übernimmt Bilder und Datensätze und legt das Trainingsprojekt im gewählten Ordner an.'],
      ['Automatisch markieren und prüfen', 'Wähle eine Klasse und starte die automatische Markierung. Korrigiere Boxen, lösche falsche Treffer und bestätige nur geprüfte Markierungen.'],
      ['Lokal trainieren', 'Richte ML einmalig ein und trainiere anschließend das sportartspezifische Modell auf deiner lokalen Hardware.'],
      ['Mit neuen Videos erweitern', 'Wähle „Neue Videos prüfen“ und einen getrennten Ordner. Bestätige Ball oder Kein Ball, korrigiere Boxen oder überspringe. Nur geprüfte Bilder werden trainiert.'],
      ['Exportieren oder austauschen', 'Exportiere ein Gerätemodell oder erstelle ein .recomodel-Paket. Das Paket enthält nur Gewichte und zusammengefasste Metadaten – keine Videos oder Frames.'],
      ['Modelle objektiv vergleichen', 'Lege geprüfte Markierungen als richtige Antworten fest und teste alle kompatiblen lokalen Modelle auf denselben Bildern. Das Ranking kombiniert mAP@0.50 und F1.'],
    ],
  },
  en: {
    preview: 'Local training on this computer', note: 'Videos, frames, and models remain on this computer', sport: 'Sport', videos: 'Working folder', choose: 'Select working folder', analyze: 'Prepare working folder', refresh: 'Safely refresh frames', analyzing: 'Extracting real frames …', images: 'Training images', annotate: 'Class', ball: 'Ball', puck: 'Puck', player: 'Player', goalkeeper: 'Goalkeeper', referee: 'Referee', goal: 'Goal', goalpost: 'Goalpost', hoop: 'Hoop', football: 'Football', americanFootball: 'American Football', select: 'Select', draw: 'New box', pan: 'Pan', undo: 'Undo', redo: 'Redo', remove: 'Delete', accept: 'Accept auto', reject: 'Reject auto', reset: 'Reset view', drag: 'Wheel zooms to the mouse · hold space = pan · B = new box · 1–9 = class · ←/→ = frame', improve: 'Improve model', setup: 'Set up ML', cudaToggle: 'Automatically set up GPU acceleration (CUDA)', cudaToggleHint: 'Only relevant on Windows with an NVIDIA GPU. If the CUDA install causes trouble, turn this off and set up again.', ensembleToggle: 'Use a second model to flag uncertain frames (slower)', ensembleToggleHint: 'Also runs another installed model and flags frames where the models disagree for priority review.', flagDisagreement: 'Models disagree', flagTemporalOutlier: 'Position deviates', freshStart: 'Train from scratch', freshStartHint: 'Ignores any existing checkpoint for this run and guarantees a start from the Apache base model. Useful when new categories were added since the last model.', epochs: 'Epochs', platformLabel: 'Platform', languageLabel: 'Language', onboardingChoiceTitle: 'How would you like to get started?', onboardingChoiceSubtitle: 'Both cover the same workflow - pick whichever you prefer.', onboardingWatchVideo: 'Watch a video', onboardingWatchVideoHint: 'About a minute long, with captions in your language.', onboardingSteps: 'Step by step', onboardingStepsHint: 'Click through at your own pace.', videoWalkthroughTitle: 'Reco Trainer - workflow', localHardware: 'Local hardware', acceleratorAppleGpu: 'Apple GPU · Metal/MPS', acceleratorCuda: (name?: string | null) => name ? `NVIDIA GPU · CUDA (${name})` : 'NVIDIA GPU · CUDA', acceleratorCpuNoCuda: 'CPU (PyTorch installed without CUDA support)', acceleratorDirectml: (name?: string | null) => `Training on the CPU · detection on ${name || 'the graphics card'} (DirectML)`, acceleratorCudaPending: (name?: string | null) => name ? `NVIDIA GPU detected (${name}) · ML not set up yet` : 'CPU', acceleratorCpu: 'CPU', testMap: 'Test mAP', valMap: 'Val mAP', noMapYet: 'mAP –', packageDescriptionGeneric: 'Contains model weights and aggregate training metadata only; no videos or images.', auto: 'Auto-label', train: 'Train locally', export: 'Apple model', share: 'Create package', importModel: 'Import model', activeModel: 'Active exchange model', noModel: 'No exchange model active', trustWarning: 'Import model packages only from a trusted source.', privacy: 'Local and private', noFolder: 'No folder selected', folderReady: 'Folder connected. Annotations are stored locally and backed up before changes.', emptyFrames: 'Select a folder and prepare videos locally.', localReady: 'prepared locally', offline: 'Local worker unavailable. Reopen Reco Trainer with its starter.', confidence: 'Minimum confidence', marked: 'annotated frames', boxes: 'boxes', pending: 'auto pending', noTraining: 'No completed training yet', testGood: 'Independent test set available', testWeak: 'At least three videos are needed for an independent test.', previewOnly: 'UI preview', validation: 'Validation', help: 'Show workflow', walkthroughTitle: 'How to improve your Reco model', back: 'Back', next: 'Next', done: 'Get started', close: 'Close', step: 'Step', updateAvailable: (version: string) => `New version ${version} available.`, updateDownload: 'Download', updateDismiss: 'Not now',
    walkthrough: [
      ['Choose a sport', 'Choose the sport first. Each sport has suitable object classes and a separate model library.'],
      ['Connect a working folder', 'Select the folder with your videos, images or datasets. The files stay on this computer and are never uploaded.'],
      ['Prepare training images', 'Reco Trainer extracts frames from videos locally, adds images and datasets, and creates the training project inside the selected folder.'],
      ['Auto-label and review', 'Choose a class and run auto-labeling. Correct boxes, delete false detections, and accept only reviewed annotations.'],
      ['Train locally', 'Set up ML once, then train the sport-specific model on your local hardware.'],
      ['Expand with new videos', 'Choose “Review new videos” and a separate folder. Confirm Ball or No ball, correct boxes, or skip. Only reviewed images are trained.'],
      ['Export or exchange', 'Export a device model or create a .recomodel package. The package contains only weights and aggregate metadata—no videos or frames.'],
      ['Compare models objectively', 'Freeze reviewed annotations as the correct answers and test every compatible local model on the same images. The ranking combines mAP@0.50 and F1.'],
    ],
  },
  es: {
    preview: 'Entrenamiento local en este equipo', note: 'Los vídeos, fotogramas y modelos permanecen en este equipo', sport: 'Deporte', videos: 'Carpeta de trabajo', choose: 'Seleccionar carpeta de trabajo', analyze: 'Preparar carpeta de trabajo', refresh: 'Actualizar fotogramas de forma segura', analyzing: 'Extrayendo fotogramas reales …', images: 'Imágenes de entrenamiento', annotate: 'Clase', ball: 'Balón', puck: 'Disco', player: 'Jugador', goalkeeper: 'Portero', referee: 'Árbitro', goal: 'Portería', goalpost: 'Postes', hoop: 'Canasta', football: 'Fútbol', americanFootball: 'Fútbol americano', select: 'Seleccionar', draw: 'Nuevo cuadro', pan: 'Mover vista', undo: 'Deshacer', redo: 'Rehacer', remove: 'Eliminar', accept: 'Aceptar automático', reject: 'Rechazar automático', reset: 'Restablecer vista', drag: 'La rueda amplía hacia el cursor · mantener espacio = mover · B = nuevo cuadro · 1–9 = clase · ←/→ = imagen', improve: 'Mejorar modelo', setup: 'Configurar ML', cudaToggle: 'Configurar automáticamente la aceleración por GPU (CUDA)', cudaToggleHint: 'Solo relevante en Windows con una GPU NVIDIA. Si la instalación de CUDA da problemas, desactívalo y vuelve a configurar.', ensembleToggle: 'Usar un segundo modelo para señalar cuadros inciertos (más lento)', ensembleToggleHint: 'Ejecuta además otro modelo instalado y marca para revisión prioritaria los cuadros en los que los modelos no coinciden.', flagDisagreement: 'Modelos en desacuerdo', flagTemporalOutlier: 'La posición se desvía', freshStart: 'Entrenar desde cero', freshStartHint: 'Ignora cualquier checkpoint existente para este entrenamiento y garantiza un inicio desde el modelo base Apache. Útil cuando se añadieron nuevas categorías desde el último modelo.', epochs: 'Épocas', platformLabel: 'Plataforma', languageLabel: 'Idioma', onboardingChoiceTitle: '¿Cómo quieres empezar?', onboardingChoiceSubtitle: 'Ambas opciones muestran el mismo proceso - elige la que prefieras.', onboardingWatchVideo: 'Ver un vídeo', onboardingWatchVideoHint: 'Alrededor de un minuto, con subtítulos en tu idioma.', onboardingSteps: 'Paso a paso', onboardingStepsHint: 'Recorre los pasos a tu propio ritmo.', videoWalkthroughTitle: 'Reco Trainer - flujo', localHardware: 'Hardware local', acceleratorAppleGpu: 'GPU de Apple · Metal/MPS', acceleratorCuda: (name?: string | null) => name ? `GPU NVIDIA · CUDA (${name})` : 'GPU NVIDIA · CUDA', acceleratorCpuNoCuda: 'CPU (PyTorch instalado sin soporte CUDA)', acceleratorDirectml: (name?: string | null) => `Entrenamiento en la CPU · detección en ${name || 'la gráfica'} (DirectML)`, acceleratorCudaPending: (name?: string | null) => name ? `GPU NVIDIA detectada (${name}) · ML aún no configurado` : 'CPU', acceleratorCpu: 'CPU', testMap: 'mAP de prueba', valMap: 'mAP de validación', noMapYet: 'mAP –', packageDescriptionGeneric: 'Contiene solo los pesos del modelo y metadatos agregados de entrenamiento; sin vídeos ni imágenes.', auto: 'Marcar automáticamente', train: 'Entrenar localmente', export: 'Modelo Apple', share: 'Crear paquete', importModel: 'Importar modelo', activeModel: 'Modelo de intercambio activo', noModel: 'Ningún modelo de intercambio activo', trustWarning: 'Importa paquetes de modelos solo de una fuente de confianza.', privacy: 'Local y privado', noFolder: 'Ninguna carpeta seleccionada', folderReady: 'Carpeta conectada. Las anotaciones se guardan localmente y se respaldan antes de los cambios.', emptyFrames: 'Selecciona una carpeta y prepara los vídeos localmente.', localReady: 'preparado localmente', offline: 'El proceso local no está disponible. Abre Reco Trainer de nuevo con su iniciador.', confidence: 'Confianza mínima', marked: 'fotogramas marcados', boxes: 'cuadros', pending: 'automáticos pendientes', noTraining: 'Aún no hay entrenamiento finalizado', testGood: 'Conjunto de prueba independiente disponible', testWeak: 'Se necesitan al menos tres vídeos para una prueba independiente.', previewOnly: 'Vista previa de la interfaz', validation: 'Validación', help: 'Mostrar el flujo', walkthroughTitle: 'Cómo mejorar tu modelo Reco', back: 'Atrás', next: 'Siguiente', done: 'Empezar', close: 'Cerrar', step: 'Paso', updateAvailable: (version: string) => `Nueva versión ${version} disponible.`, updateDownload: 'Descargar', updateDismiss: 'Ahora no',
    walkthrough: [
      ['Elige un deporte', 'Elige primero el deporte. Cada deporte tiene clases de objetos adecuadas y una biblioteca de modelos independiente.'],
      ['Conecta una carpeta de trabajo', 'Selecciona la carpeta con tus vídeos, imágenes o conjuntos de datos. Los archivos permanecen en este equipo y nunca se suben.'],
      ['Prepara las imágenes', 'Reco Trainer extrae fotogramas de los vídeos localmente, añade imágenes y conjuntos de datos y crea el proyecto de entrenamiento dentro de la carpeta seleccionada.'],
      ['Marca automáticamente y revisa', 'Elige una clase y ejecuta el marcado automático. Corrige cuadros, elimina detecciones falsas y acepta solo las marcas revisadas.'],
      ['Entrena localmente', 'Configura ML una vez y entrena el modelo específico del deporte con tu hardware local.'],
      ['Amplía con vídeos nuevos', 'Elige «Revisar vídeos nuevos» y una carpeta separada. Confirma Balón o No es balón, corrige cuadros u omite. Solo se entrenan imágenes revisadas.'],
      ['Exporta o intercambia', 'Exporta un modelo para el dispositivo o crea un paquete .recomodel. Solo contiene pesos y metadatos agregados; nunca vídeos ni fotogramas.'],
      ['Compara modelos objetivamente', 'Fija las anotaciones revisadas como respuestas correctas y prueba todos los modelos locales compatibles con las mismas imágenes. La clasificación combina mAP@0.50 y F1.'],
    ],
  },
  fr: {
    preview: 'Entraînement local sur cet ordinateur', note: 'Les vidéos, images et modèles restent sur cet ordinateur', sport: 'Sport', videos: 'Dossier de travail', choose: 'Sélectionner le dossier de travail', analyze: 'Préparer le dossier de travail', refresh: 'Actualiser les images en sécurité', analyzing: 'Extraction des images réelles …', images: 'Images d’entraînement', annotate: 'Classe', ball: 'Ballon', puck: 'Palet', player: 'Joueur', goalkeeper: 'Gardien', referee: 'Arbitre', goal: 'But', goalpost: 'Poteaux', hoop: 'Panier', football: 'Football', americanFootball: 'Football américain', select: 'Sélectionner', draw: 'Nouvelle boîte', pan: 'Déplacer la vue', undo: 'Annuler', redo: 'Rétablir', remove: 'Supprimer', accept: 'Accepter auto', reject: 'Refuser auto', reset: 'Réinitialiser la vue', drag: 'La molette zoome vers la souris · maintenir espace = déplacer · B = nouvelle boîte · 1–9 = classe · ←/→ = image', improve: 'Améliorer le modèle', setup: 'Configurer le ML', cudaToggle: 'Configurer automatiquement l’accélération GPU (CUDA)', cudaToggleHint: 'Pertinent uniquement sous Windows avec une GPU NVIDIA. En cas de problème avec l’installation CUDA, désactivez puis reconfigurez.', ensembleToggle: 'Utiliser un second modèle pour signaler les images incertaines (plus lent)', ensembleToggleHint: 'Exécute aussi un autre modèle installé et signale pour une révision prioritaire les images où les modèles sont en désaccord.', flagDisagreement: 'Modèles en désaccord', flagTemporalOutlier: 'La position dévie', freshStart: 'Entraîner à partir de zéro', freshStartHint: 'Ignore tout checkpoint existant pour cet entraînement et garantit un démarrage depuis le modèle de base Apache. Utile lorsque de nouvelles catégories ont été ajoutées depuis le dernier modèle.', epochs: 'Époques', platformLabel: 'Plateforme', languageLabel: 'Langue', onboardingChoiceTitle: 'Comment souhaitez-vous commencer ?', onboardingChoiceSubtitle: 'Les deux présentent le même parcours - choisissez celle que vous préférez.', onboardingWatchVideo: 'Regarder une vidéo', onboardingWatchVideoHint: 'Environ une minute, avec des sous-titres dans votre langue.', onboardingSteps: 'Étape par étape', onboardingStepsHint: 'Parcourez les étapes à votre rythme.', videoWalkthroughTitle: 'Reco Trainer - parcours', localHardware: 'Matériel local', acceleratorAppleGpu: 'GPU Apple · Metal/MPS', acceleratorCuda: (name?: string | null) => name ? `GPU NVIDIA · CUDA (${name})` : 'GPU NVIDIA · CUDA', acceleratorCpuNoCuda: 'CPU (PyTorch installé sans support CUDA)', acceleratorDirectml: (name?: string | null) => `Entraînement sur le CPU · détection sur ${name || 'la carte graphique'} (DirectML)`, acceleratorCudaPending: (name?: string | null) => name ? `GPU NVIDIA détectée (${name}) · ML pas encore configuré` : 'CPU', acceleratorCpu: 'CPU', testMap: 'mAP de test', valMap: 'mAP de validation', noMapYet: 'mAP –', packageDescriptionGeneric: 'Contient uniquement les poids du modèle et des métadonnées d’entraînement agrégées ; aucune vidéo ni image.', auto: 'Marquage automatique', train: 'Entraîner localement', export: 'Modèle Apple', share: 'Créer le paquet', importModel: 'Importer un modèle', activeModel: 'Modèle d’échange actif', noModel: 'Aucun modèle d’échange actif', trustWarning: 'Importez uniquement des paquets provenant d’une source fiable.', privacy: 'Local et privé', noFolder: 'Aucun dossier sélectionné', folderReady: 'Dossier connecté. Les annotations sont stockées localement et sauvegardées avant modification.', emptyFrames: 'Sélectionnez un dossier et préparez les vidéos localement.', localReady: 'préparé localement', offline: 'Le processus local est indisponible. Rouvrez Reco Trainer avec son lanceur.', confidence: 'Confiance minimale', marked: 'images annotées', boxes: 'boîtes', pending: 'autos en attente', noTraining: 'Aucun entraînement terminé', testGood: 'Jeu de test indépendant disponible', testWeak: 'Au moins trois vidéos sont nécessaires pour un test indépendant.', previewOnly: 'Aperçu de l’interface', validation: 'Validation', help: 'Afficher le parcours', walkthroughTitle: 'Comment améliorer votre modèle Reco', back: 'Retour', next: 'Suivant', done: 'Commencer', close: 'Fermer', step: 'Étape', updateAvailable: (version: string) => `Nouvelle version ${version} disponible.`, updateDownload: 'Télécharger', updateDismiss: 'Pas maintenant',
    walkthrough: [
      ['Choisissez un sport', 'Choisissez d’abord le sport. Chaque sport possède des classes adaptées et une bibliothèque de modèles distincte.'],
      ['Connectez un dossier de travail', 'Sélectionnez le dossier contenant vos vidéos, images ou jeux de données. Les fichiers restent sur cet ordinateur et ne sont jamais envoyés.'],
      ['Préparez les images', 'Reco Trainer extrait localement des images des vidéos, ajoute images et jeux de données et crée le projet d’entraînement dans le dossier sélectionné.'],
      ['Marquez automatiquement et vérifiez', 'Choisissez une classe et lancez le marquage automatique. Corrigez les boîtes, supprimez les détections erronées et n’acceptez que les annotations vérifiées.'],
      ['Entraînez localement', 'Configurez le ML une fois, puis entraînez le modèle propre au sport sur votre matériel local.'],
      ['Étendez avec de nouvelles vidéos', 'Choisissez « Vérifier de nouvelles vidéos » et un dossier séparé. Confirmez Ballon ou Pas de ballon, corrigez ou ignorez. Seules les images vérifiées sont entraînées.'],
      ['Exportez ou échangez', 'Exportez un modèle pour l’appareil ou créez un paquet .recomodel. Il contient uniquement les poids et des métadonnées agrégées, sans vidéos ni images.'],
      ['Comparez objectivement les modèles', 'Figez les annotations vérifiées comme bonnes réponses et testez tous les modèles locaux compatibles sur les mêmes images. Le classement combine mAP@0.50 et F1.'],
    ],
  },
};

export default function Home() {
  const [platform, setPlatform] = useState<Platform>('mac');
  const [language, setLanguage] = useState<Language>('de');
  const [sport, setSport] = useState<Sport>('basketball');
  const [category, setCategory] = useState('ball');
  // Separate from `category` (single-select, used for hand-drawing a box):
  // this drives the multi-select "Auto-label" checkboxes so one run can add
  // several classes at once instead of one category per run.
  const [autoLabelCategories, setAutoLabelCategories] = useState<string[]>(['ball']);
  const [mode, setMode] = useState<ToolMode>('draw');
  // Space held = temporary pan; the chosen tool (for example "New box") stays selected meanwhile.
  const [spaceHeld, setSpaceHeld] = useState(false);
  const toolMode: ToolMode = spaceHeld ? 'pan' : mode;
  const [trainingCollapsed, setTrainingCollapsed] = useState(() => {
    try { return window.localStorage.getItem('reco-training-collapsed-v1') === 'yes'; } catch { return false; }
  });
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [threshold, setThreshold] = useState(.35);
  // 100 rather than RF-DETR's default 20: early stopping (see train()'s
  // patience in ml_worker.py - half the requested epochs, capped at 20
  // epochs with no improvement) already cuts a run short once it plateaus,
  // so a higher ceiling only gives it room to keep improving instead of
  // being cut off arbitrarily at epoch 20.
  const [epochs, setEpochs] = useState(100);
  const [framesPerVideo, setFramesPerVideo] = useState(60);
  const [modelSize, setModelSize] = useState<ModelSize>('nano');
  const [useCuda, setUseCuda] = useState(true);
  const [useEnsembleDisagreement, setUseEnsembleDisagreement] = useState(false);
  const [trainFreshStart, setTrainFreshStart] = useState(false);
  const [trainDialogOpen, setTrainDialogOpen] = useState(false);
  const [hubOpen, setHubOpen] = useState(false);
  const [hubSharing, setHubSharing] = useState<string | null>(null);
  const [anonymizeFraction, setAnonymizeFraction] = useState(0);
  const [fieldEditorOpen, setFieldEditorOpen] = useState(false);
  const [recoExportOpen, setRecoExportOpen] = useState(false);
  const [onnxForm, setOnnxForm] = useState<{ name: string; classNames: string; inputSize: number; license: string } | null>(null);
  const [fieldNudgeDismissed, setFieldNudgeDismissed] = useState(false);
  // Before pre-labelling: offer to set the field boundary first when there is none yet (once per session).
  const [fieldOffer, setFieldOffer] = useState<null | (() => void)>(null);
  const [fieldOfferSkipped, setFieldOfferSkipped] = useState(false);
  const [workspaceView, setWorkspaceView] = useState<'training' | 'benchmark' | 'simulation' | 'augment'>('training');
  const [walkthroughOpen, setWalkthroughOpen] = useState(false);
  const [whatsNewOpen, setWhatsNewOpen] = useState(false);
  const [walkthroughStep, setWalkthroughStep] = useState(0);
  const [onboardingChoiceOpen, setOnboardingChoiceOpen] = useState(false);
  const [videoWalkthroughOpen, setVideoWalkthroughOpen] = useState(false);
  const [languagePromptOpen, setLanguagePromptOpen] = useState(false);
  const [availableUpdate, setAvailableUpdate] = useState<{ version: string; url: string; beta: boolean } | null>(null);
  const [betaUpdates, setBetaUpdates] = useState(false);
  const [inLauncher, setInLauncher] = useState(false);
  const [channelNote, setChannelNote] = useState<{ kind: 'off' } | { kind: 'back'; version: string } | null>(null);
  const [dismissedUpdateVersion, setDismissedUpdateVersion] = useState('');
  const [worker, setWorker] = useState<WorkerStatus | null>(null);
  const [workerOnline, setWorkerOnline] = useState(false);
  const [api, setAPI] = useState(DEFAULT_API);
  const [selectedFrameID, setSelectedFrameID] = useState<string | null>(null);
  const [selectedAnnotationID, setSelectedAnnotationID] = useState<string | null>(null);
  const [gesture, setGesture] = useState<Gesture | null>(null);
  const [history, setHistory] = useState<LocalAnnotation[][]>([]);
  const [future, setFuture] = useState<LocalAnnotation[][]>([]);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const pointers = useRef(new Map<number, { x: number; y: number }>());
  const [viewportSize, setViewportSize] = useState<Size>({ width: 0, height: 0 });
  const viewportObserver = useRef<ResizeObserver | null>(null);
  const viewportNode = useRef<HTMLDivElement | null>(null);
  // Latest view for event handlers that fire several times between renders (wheel, trackpad).
  const viewRef = useRef<View>({ zoom: 1, pan: { x: 0, y: 0 } });
  const wheelHandler = useRef<(event: WheelEvent) => void>(() => undefined);
  const onViewportWheel = useCallback((event: WheelEvent) => wheelHandler.current(event), []);
  // The viewer's pixel size drives the SVG viewBox (see viewport.ts); it changes with the window.
  const viewportRef = useCallback((node: HTMLDivElement | null) => {
    viewportObserver.current?.disconnect();
    viewportObserver.current = null;
    viewportNode.current?.removeEventListener('wheel', onViewportWheel);
    viewportNode.current = node;
    if (!node) return;
    // Not React's onWheel: that listener is passive, so it could not stop the workspace from scrolling.
    node.addEventListener('wheel', onViewportWheel, { passive: false });
    const update = () => setViewportSize((current) => current.width === node.clientWidth && current.height === node.clientHeight ? current : { width: node.clientWidth, height: node.clientHeight });
    update();
    viewportObserver.current = new ResizeObserver(update);
    viewportObserver.current.observe(node);
  }, [onViewportWheel]);
  const pinch = useRef<{ distance: number; centerX: number; centerY: number; zoom: number; panX: number; panY: number } | null>(null);

  const t = copy[language];
  const et = editorText[language];
  const x = extraText[language];
  const h = hintText[language];
  const ft = frameCopy[language];
  const at = activeCopy[language];
  const frames = worker?.frames ?? [];
  const isFlaggedForReview = (frame: LocalFrame) => (frame.reviewFlags?.length ?? 0) > 0;
  const flaggedFrames = frames.filter((frame) => isFlaggedForReview(frame) && frame.reviewStatus !== 'candidate');
  const [flaggedOnly, setFlaggedOnly] = useState(false);
  const [splitFilter, setSplitFilter] = useState<SplitFilterValue>('all');
  const pendingAutoFrames = frames.filter(hasPendingAuto);
  // Ordinary review candidates that already carry boxes: out of training only until someone confirms them.
  const adoptableCandidates = frames.filter((frame) => frame.reviewStatus === 'candidate' && !frame.heldOut && frame.annotations.length > 0);
  const removableUnlabelled = (worker?.splits ? frames.filter((frame) => !worker.splits!.roles[frame.id] && frame.reviewStatus !== 'candidate' && !frame.heldOut && !frame.annotations.length && !frame.emptyConfirmed) : []);
  const effectiveFilter: SplitFilterValue = splitFilter === 'auto' && !pendingAutoFrames.length ? 'all' : splitFilter;
  const [storedRefine, setStoredRefine] = useState<FrameRefine>(loadRefine);
  const projectClasses = worker?.stats?.classes ?? [];
  const expected = expectedClasses(frames, projectClasses);
  const incompleteIds = incompleteFrameIds(frames, expected);
  // A remembered class that this project does not have must not hide every image.
  const refine: FrameRefine = storedRefine.category && !projectClasses.includes(storedRefine.category) ? { ...storedRefine, classMode: 'any', category: '' } : storedRefine;
  const setRefine = (next: FrameRefine) => { setStoredRefine(next); saveRefine(next); };
  const listedFrames = refineFrames(filterFrames(flaggedOnly && flaggedFrames.length ? flaggedFrames : frames, worker?.splits, effectiveFilter), refine.incomplete && !incompleteIds.size ? { ...refine, incomplete: false } : refine, selectedFrameID, incompleteIds);
  const candidates = frames.filter((frame) => frame.reviewStatus === 'candidate' && !frame.heldOut).sort((left, right) => {
    const flagged = Number(isFlaggedForReview(right)) - Number(isFlaggedForReview(left));
    if (flagged !== 0) return flagged;
    const confidence = (frame: LocalFrame) => frame.annotations.find((item) => item.category === category)?.confidence;
    const a = confidence(left), b = confidence(right);
    if (a == null && b != null) return 1;
    if (a != null && b == null) return -1;
    return Math.abs((a ?? 1) - .35) - Math.abs((b ?? 1) - .35);
  });
  // Images the next training does not use because nobody has labelled them yet (candidates and the independent test have their own review).
  const unlabelledFrames = worker?.splits ? frames.filter((frame) => !worker.splits!.roles[frame.id] && frame.reviewStatus !== 'candidate' && !frame.heldOut) : [];
  function labelRest() {
    setTrainDialogOpen(false);
    setFlaggedOnly(false);
    setSplitFilter('none');
    const first = unlabelledFrames.find((frame) => !frame.annotations.length) ?? unlabelledFrames[0];
    if (first) setSelectedFrameID(first.id);
  }
  const independentCandidates = frames.filter((frame) => frame.reviewStatus === 'candidate' && frame.heldOut).sort((left, right) => Number(isFlaggedForReview(right)) - Number(isFlaggedForReview(left)));
  const framesReady = frames.length > 0;
  const selectedFrameIndex = Math.max(0, frames.findIndex((frame) => frame.id === selectedFrameID));
  // The arrows follow the list as filtered and sorted; without a list position they fall back to all images.
  const navFrames = listedFrames.some((frame) => frame.id === selectedFrameID) ? listedFrames : frames;
  const navIndex = Math.max(0, navFrames.findIndex((frame) => frame.id === selectedFrameID));
  const selectedFrame = frames.find((frame) => frame.id === selectedFrameID) ?? frames[0];
  const selectedAnnotation = selectedFrame?.annotations.find((annotation) => annotation.id === selectedAnnotationID) ?? null;
  const folderName = worker?.folderName ?? '';
  const isWorking = worker?.busy ?? false;
  const refreshStatus = useRef<(() => void) | null>(null);
  const [exportOpen, setExportOpen] = useState(false);
  const [consistencyOpen, setConsistencyOpen] = useState(false);
  const [advanced, setAdvanced] = useState<AdvancedSettings>(() => {
    try { return { ...DEFAULT_ADVANCED, ...JSON.parse(window.localStorage.getItem('reco-advanced-v1') || '{}') }; } catch { return DEFAULT_ADVANCED; }
  });
  const [hintsEnabled, setHintsEnabled] = useState(() => {
    try { return window.localStorage.getItem('reco-hints-v1') !== 'off'; } catch { return true; }
  });
  const toggleHints = () => { const next = !hintsEnabled; setHintsEnabled(next); try { window.localStorage.setItem('reco-hints-v1', next ? 'on' : 'off'); } catch { /* per-viewer convenience only */ } };
  const changeAdvanced = (next: AdvancedSettings) => { setAdvanced(next); try { window.localStorage.setItem('reco-advanced-v1', JSON.stringify(next)); } catch { /* per-viewer convenience only */ } };
  const categories = sport === 'basketball' ? ['ball', 'player', 'referee', 'hoop'] : sport === 'hockey' ? ['puck', 'player', 'goalkeeper', 'referee', 'goal'] : sport === 'rugby' || sport === 'american_football' ? ['ball', 'player', 'referee', 'goalpost'] : ['ball', 'player', 'goalkeeper', 'referee', 'goal'];
  const sportDisplayName = (value: Sport) => value === 'basketball' ? 'Basketball' : value === 'football' ? t.football : value === 'futsal' ? 'Futsal' : value === 'handball' ? 'Handball' : value === 'hockey' ? 'Hockey' : value === 'rugby' ? 'Rugby' : value === 'lacrosse' ? 'Lacrosse' : t.americanFootball;
  const sportName = sportDisplayName(sport);
  const categoryName = (value: string) => ({ ball: t.ball, puck: t.puck, player: t.player, goalkeeper: t.goalkeeper, referee: t.referee, goal: t.goal, goalpost: t.goalpost, hoop: t.hoop }[value] ?? value);
  const reviewFlagLabel = (flag: string) => ({ 'ensemble-disagreement': t.flagDisagreement, 'temporal-outlier': t.flagTemporalOutlier, 'detector-disagreement': x.flagDetector, 'players-vanished': x.flagVanished, 'vlm-issue': x.flagVlm }[flag] ?? flag);
  const activeModel = worker?.modelLibrary?.packages.find((item) => item.packageID === worker.modelLibrary?.activePackageID);
  const modelUi = language === 'de'
    ? { title: 'Modellverwaltung', active: 'AKTIV', best: 'BESTES', activate: 'Aktivieren', rename: 'Umbenennen', remove: 'Löschen', prompt: 'Neuer Modellname', confirm: 'Dieses archivierte Modell dauerhaft löschen?' }
    : language === 'es'
      ? { title: 'Biblioteca de modelos', active: 'ACTIVO', best: 'MEJOR', activate: 'Activar', rename: 'Renombrar', remove: 'Eliminar', prompt: 'Nuevo nombre del modelo', confirm: '¿Eliminar permanentemente este modelo archivado?' }
      : language === 'fr'
        ? { title: 'Bibliothèque de modèles', active: 'ACTIF', best: 'MEILLEUR', activate: 'Activer', rename: 'Renommer', remove: 'Supprimer', prompt: 'Nouveau nom du modèle', confirm: 'Supprimer définitivement ce modèle archivé ?' }
        : { title: 'Model library', active: 'ACTIVE', best: 'BEST', activate: 'Activate', rename: 'Rename', remove: 'Delete', prompt: 'New model name', confirm: 'Permanently delete this archived model?' };

  useEffect(() => {
    if (candidates.length && selectedFrame?.reviewStatus !== 'candidate' && worker?.operation === 'ready') {
      setSelectedFrameID(candidates[0].id);
    }
  }, [candidates.length, worker?.operation]);

  useEffect(() => {
    const candidate = new URLSearchParams(window.location.search).get('worker');
    if (candidate && /^http:\/\/127\.0\.0\.1:\d{2,5}$/.test(candidate)) setAPI(candidate);
    const savedLanguage = window.localStorage.getItem('reco-language-v1') as Language | null;
    if (savedLanguage && ['de', 'en', 'es', 'fr'].includes(savedLanguage)) {
      setLanguage(savedLanguage);
      if (window.localStorage.getItem('reco-walkthrough-complete-v2') !== 'yes') setOnboardingChoiceOpen(true);
    } else {
      setLanguagePromptOpen(true);
    }
    // "What's new" once after an update; a first start gets the walkthrough instead.
    try {
      const seen = window.localStorage.getItem(WHATS_NEW_SEEN_KEY);
      const returning = window.localStorage.getItem('reco-walkthrough-complete-v2') === 'yes';
      if (!returning) window.localStorage.setItem(WHATS_NEW_SEEN_KEY, CURRENT_VERSION);
      else if (whatsNewFor(CURRENT_VERSION) && (!seen || isNewerVersion(CURRENT_VERSION, seen))) setWhatsNewOpen(true);
    } catch { /* storage unavailable: skip the popup */ }
    setDismissedUpdateVersion(window.localStorage.getItem(DISMISSED_UPDATE_KEY) ?? '');
    setUseCuda(window.localStorage.getItem('reco-use-cuda-v1') !== 'no');
    setFieldNudgeDismissed(window.localStorage.getItem('reco-field-nudge-dismissed-v1') === 'yes');
  }, []);

  // Best-effort check against GitHub's public releases API, once per load and when the beta switch changes.
  // Failures (offline, rate-limited, unexpected response) are silently
  // ignored - this must never interrupt the user. Only the releases endpoint
  // is contacted; no project data leaves the computer.
  const checkForUpdate = useCallback(async (beta: boolean) => {
    try {
      const response = await fetch(beta ? ALL_RELEASES_API : LATEST_RELEASE_API, { headers: { Accept: 'application/vnd.github+json' } });
      if (!response.ok) return;
      const answer = await response.json() as GithubRelease | GithubRelease[];
      const release = pickRelease(Array.isArray(answer) ? answer : [answer], beta);
      if (!release?.tag_name) { setAvailableUpdate(null); return; }
      const version = versionOf(release.tag_name);
      setAvailableUpdate(isNewerVersion(version, CURRENT_VERSION) ? { version, url: release.html_url || LATEST_RELEASE_PAGE, beta: !!release.prerelease } : null);
    } catch { /* offline or blocked - stay silent */ }
  }, []);

  useEffect(() => {
    // The Mac app (launcher) checks for and installs updates itself, and has its own beta switch in its menu.
    if (new URLSearchParams(window.location.search).has('launcher')) { setInLauncher(true); return; }
    let beta = false;
    try {
      beta = window.localStorage.getItem(BETA_UPDATES_KEY) === 'yes';
      if (RELEASE_CHANNEL === 'beta') window.localStorage.setItem(LAST_BETA_KEY, CURRENT_VERSION);
      else if (betaIsOver(CURRENT_VERSION, RELEASE_CHANNEL, window.localStorage.getItem(LAST_BETA_KEY))) {
        // A regular version newer than the beta this browser ran: back to stable, switch off.
        window.localStorage.removeItem(LAST_BETA_KEY);
        if (beta) setChannelNote({ kind: 'back', version: CURRENT_VERSION });
        window.localStorage.removeItem(BETA_UPDATES_KEY);
        beta = false;
      }
    } catch { /* storage unavailable: stable */ }
    setBetaUpdates(beta);
    void checkForUpdate(beta);
  }, [checkForUpdate]);

  function toggleBetaUpdates() {
    const c = channelText[language];
    if (betaUpdates) {
      setBetaUpdates(false);
      window.localStorage.removeItem(BETA_UPDATES_KEY);
      setChannelNote({ kind: 'off' });
      void checkForUpdate(false);
      return;
    }
    if (!window.confirm(c.confirm)) return;
    setBetaUpdates(true);
    window.localStorage.setItem(BETA_UPDATES_KEY, 'yes');
    setChannelNote(null);
    void checkForUpdate(true);
  }

  function dismissUpdate(version: string) {
    setDismissedUpdateVersion(version);
    window.localStorage.setItem(DISMISSED_UPDATE_KEY, version);
  }

  function chooseLanguage(nextLanguage: Language) {
    setLanguage(nextLanguage);
    window.localStorage.setItem('reco-language-v1', nextLanguage);
    setLanguagePromptOpen(false);
    setOnboardingChoiceOpen(true);
  }

  function finishOnboarding() {
    window.localStorage.setItem('reco-walkthrough-complete-v2', 'yes');
    setOnboardingChoiceOpen(false);
    setWalkthroughOpen(false);
    setVideoWalkthroughOpen(false);
  }

  useEffect(() => {
    let active = true;
    const poll = async () => {
      try {
        const response = await fetch(`${api}/api/status`, { cache: 'no-store' });
        if (!response.ok) throw new Error('worker offline');
        const status = await response.json() as WorkerStatus;
        if (!active) return;
        setWorker(status); setWorkerOnline(true);
        setSelectedFrameID((current) => current && status.frames.some((frame) => frame.id === current) ? current : status.frames[0]?.id ?? null);
      } catch { if (active) setWorkerOnline(false); }
    };
    refreshStatus.current = () => { void poll(); };
    void poll();
    const timer = window.setInterval(poll, 900);
    return () => { active = false; window.clearInterval(timer); };
  }, [api]);

  useEffect(() => {
    // A YOLO model (modelSize yolo-…) keeps the RF-DETR size choice as it is.
    if (activeModel?.modelSize && (['nano', 'small', 'medium', 'large'] as string[]).includes(activeModel.modelSize)) setModelSize(activeModel.modelSize);
  }, [activeModel?.packageID, activeModel?.modelSize]);

  useEffect(() => { setSelectedAnnotationID(null); setGesture(null); setHistory([]); setFuture([]); }, [selectedFrameID]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      // Never while typing or inside a dialog; buttons do not block shortcuts (a just-clicked
      // "New box" button keeps the focus).
      if (target?.closest('input, select, textarea, [contenteditable="true"], [role="dialog"], dialog')) return;
      const plain = !event.metaKey && !event.ctrlKey && !event.altKey;
      const editing = workspaceView === 'training' && Boolean(selectedFrame);
      if (editing && plain && event.code === 'Space') {
        event.preventDefault();
        if (target?.matches('button, [role="button"]')) target.blur();  // space would also "click" it
        if (!event.repeat) setSpaceHeld(true);
        return;
      }
      if (editing && plain && !event.shiftKey && event.key.toLowerCase() === 'b') { event.preventDefault(); setSelectedAnnotationID(null); setMode('draw'); return; }
      if (editing && plain && /^[1-9]$/.test(event.key)) {
        const next = categories[Number(event.key) - 1];
        if (next) { event.preventDefault(); void changeCategory(next); }
        return;
      }
      if (target?.matches('button, [role="button"]') && (event.key === 'Enter' || event.key === ' ')) return;
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'z') { event.preventDefault(); if (event.shiftKey) void redo(); else void undo(); }
      else if ((event.key === 'Delete' || event.key === 'Backspace') && selectedAnnotationID) { event.preventDefault(); void removeSelected(); }
      else if (event.key === 'ArrowRight' && navFrames[navIndex + 1]) { event.preventDefault(); chooseFrame(navFrames[navIndex + 1].id); }
      else if (event.key === 'ArrowLeft' && navFrames[navIndex - 1]) { event.preventDefault(); chooseFrame(navFrames[navIndex - 1].id); }
      else if (event.key === 'Escape') { setSelectedAnnotationID(null); setGesture(null); }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  });
  useEffect(() => {
    const release = (event?: KeyboardEvent) => { if (!event || event.code === 'Space') setSpaceHeld(false); };
    const onBlur = () => release();
    window.addEventListener('keyup', release);
    window.addEventListener('blur', onBlur);
    return () => { window.removeEventListener('keyup', release); window.removeEventListener('blur', onBlur); };
  }, []);

  async function post(path: string, payload: Record<string, unknown> = {}) {
    // Always include the current UI language, even for call sites that don't
    // pass one themselves - local_worker.py's own status/error messages (as
    // opposed to ml_worker.py subprocess output, which already gets its own
    // --language) read this from the request body via its localized() helper.
    const response = await fetch(`${api}${path}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ...payload, language }) });
    const result = (await response.json()) as { error?: string; status?: WorkerStatus };
    if (!response.ok) throw new Error(result.error || 'Local worker failed');
    if (result.status) setWorker(result.status as WorkerStatus);
    return result;
  }

  function updateFrameLocally(annotations: LocalAnnotation[]) {
    if (!selectedFrame) return;
    setWorker((current) => current ? { ...current, frames: current.frames.map((frame) => frame.id === selectedFrame.id ? { ...frame, annotations: cloneAnnotations(annotations) } : frame) } : current);
  }

  async function commitAnnotations(annotations: LocalAnnotation[], remember = true) {
    if (!selectedFrame) return;
    const before = cloneAnnotations(selectedFrame.annotations);
    if (remember) { setHistory((items) => [...items, before].slice(-10)); setFuture([]); }
    updateFrameLocally(annotations);
    try { await post('/api/annotations', { frameId: selectedFrame.id, annotations }); }
    catch (error) { updateFrameLocally(before); setWorker((current) => current ? { ...current, error: String(error) } : current); }
  }

  async function chooseFolder() {
    try {
      const result = await post('/api/select-folder');
      if (result.status?.sport) { setSport(result.status.sport as Sport); setCategory(result.status.sport === 'hockey' ? 'puck' : 'ball'); setAutoLabelCategories([result.status.sport === 'hockey' ? 'puck' : 'ball']); }
      if (result.status?.framesPerVideo) setFramesPerVideo(result.status.framesPerVideo as number);
    } catch (error) { setWorker((current) => current ? { ...current, error: String(error) } : current); }
  }
  async function preparePreview() { if (!folderName || isWorking) return; try { await post('/api/prepare', { sport, framesPerVideo }); } catch (error) { setWorker((current) => current ? { ...current, error: String(error) } : current); } }
  // A frame without boxes only goes into training once it is confirmed empty (ml_worker.trains_on).
  async function toggleEmpty() {
    if (!selectedFrame || selectedFrame.annotations.length) return;
    const emptyConfirmed = !selectedFrame.emptyConfirmed;
    try { await post('/api/annotations', { frameId: selectedFrame.id, annotations: [], emptyConfirmed }); }
    catch (error) { setWorker((current) => current ? { ...current, error: String(error) } : current); }
  }
  async function removeFrame() {
    if (!selectedFrame || isWorking || !window.confirm(ft.confirm)) return;
    const next = navFrames[navIndex + 1] ?? navFrames[navIndex - 1];
    try {
      await post('/api/remove-frame', { frameId: selectedFrame.id });
      setSelectedFrameID(next?.id ?? null);
      setSelectedAnnotationID(null); setHistory([]); setFuture([]);
    } catch (error) { setWorker((current) => current ? { ...current, error: String(error) } : current); }
  }
  async function adoptAllCandidates() {
    if (isWorking || !adoptableCandidates.length || !window.confirm(adoptLabel(language).allConfirm(adoptableCandidates.length))) return;
    try {
      await post('/api/adopt-candidates', { frameIds: adoptableCandidates.map((frame) => frame.id) });
      setSelectedAnnotationID(null); setHistory([]); setFuture([]);
    } catch (error) { setWorker((current) => current ? { ...current, error: String(error) } : current); }
  }
  async function removeUnlabelledFrames() {
    if (isWorking || !removableUnlabelled.length || !window.confirm(splitText[language].removeUnlabelledConfirm(removableUnlabelled.length))) return;
    try {
      await post('/api/remove-unlabelled-frames', { frameIds: removableUnlabelled.map((frame) => frame.id) });
      setSelectedFrameID(null); setSelectedAnnotationID(null); setHistory([]); setFuture([]);
    } catch (error) { setWorker((current) => current ? { ...current, error: String(error) } : current); }
  }
  async function revealTrainingFolder() {
    try { await post('/api/reveal-training-folder'); }
    catch (error) { setWorker((current) => current ? { ...current, error: String(error) } : current); }
  }
  async function saveFieldGeometry(geometry: FieldGeometry, applyToAll: boolean) {
    await post('/api/field-geometry', { ...geometry, video: fieldFrame?.videoName ?? '', applyToAll });
    setFieldEditorOpen(false);
  }
  async function removeFieldGeometry(applyToAll: boolean) {
    await post('/api/field-geometry', { remove: true, video: fieldFrame?.videoName ?? '', applyToAll });
    setFieldEditorOpen(false);
  }
  function closeWhatsNew() {
    setWhatsNewOpen(false);
    try { window.localStorage.setItem(WHATS_NEW_SEEN_KEY, CURRENT_VERSION); } catch { /* optional */ }
  }
  function dismissFieldNudge() {
    window.localStorage.setItem('reco-field-nudge-dismissed-v1', 'yes');
    setFieldNudgeDismissed(true);
  }
  async function runML(path: string, extra: Record<string, unknown> = {}) { try { await post(path, { model: modelSize, epochs, language, category, threshold, ...extra }); } catch (error) { setWorker((current) => current ? { ...current, error: String(error) } : current); } }
  function startTraining(request: TrainRequest) {
    setTrainDialogOpen(false);
    setTrainFreshStart(request.freshStart);
    setEpochs(Math.min(200, request.epochs));
    // One model with a fixed number of epochs stays the plain training it always was.
    if (request.models.length === 1 && request.models[0] === modelSize && !request.autoEpochs && !request.sweep) {
      void runML('/api/train', { epochs: request.epochs, freshStart: request.freshStart, anonymizeFraction, newTestPercent: request.newTestPercent });
    } else {
      void runML('/api/train-batch', { ...request, anonymizeFraction });  // carries newTestPercent
    }
  }
  async function createPackage() {
    const promptText = language === 'de' ? 'Wie soll das Modellpaket heißen?' : language === 'es' ? '¿Cómo debe llamarse el paquete del modelo?' : language === 'fr' ? 'Comment nommer le paquet du modèle ?' : 'What should the model package be called?';
    const suggestion = `${sportName} · ${modelSize.charAt(0).toUpperCase()}${modelSize.slice(1)}`;
    const name = window.prompt(promptText, suggestion)?.trim();
    if (name) await runML('/api/package-model', { name });
  }
  const trainedModel = Boolean(worker?.lastTraining);
  function noFieldYet() {
    return !worker?.fieldGeometry && Object.keys(worker?.fieldGeometries ?? {}).length === 0;
  }
  /** Runs a pre-labelling start, after asking about the field boundary when there is none. */
  function withFieldOffer(start: () => void) {
    if (framesReady && noFieldYet() && !fieldOfferSkipped) setFieldOffer(() => start);
    else start();
  }
  async function startActiveLearning() {
    try { await post('/api/active-learning', { model: modelSize, language, category, threshold: .12, framesPerVideo, compareModels: useEnsembleDisagreement }); }
    catch (error) { setWorker((current) => current ? { ...current, error: String(error) } : current); }
  }
  /** The candidate after the current one in the queue (then the first one that is left), so a decision never jumps back. */
  function nextCandidate(queue: LocalFrame[], current: LocalFrame): LocalFrame | undefined {
    const position = queue.findIndex((frame) => frame.id === current.id);
    return queue.slice(position + 1).find((frame) => frame.id !== current.id) ?? queue.find((frame) => frame.id !== current.id);
  }
  async function chooseVideoRole(videoID: string, role: 'train' | 'valid' | 'test' | 'auto') {
    try { await post('/api/video-role', { videoID, role }); }
    catch (error) { setWorker((current) => current ? { ...current, error: String(error) } : current); }
  }
  async function reviewCandidate(decision: 'ball' | 'no-ball') {
    if (!selectedFrame || selectedFrame.reviewStatus !== 'candidate') return;
    const next = nextCandidate(candidates, selectedFrame);
    // Select the next image first: once the decision is saved, the worker status makes the effect
    // above pick the front of the queue, which would win over the image chosen afterwards.
    const previous = selectedFrame.id;
    if (next) setSelectedFrameID(next.id);
    try {
      await post('/api/review-candidate', { frameId: selectedFrame.id, decision, category });
      setSelectedAnnotationID(null); setHistory([]); setFuture([]);
    } catch (error) { setSelectedFrameID(previous); setWorker((current) => current ? { ...current, error: String(error) } : current); }
  }
  /** Takes an ordinary review candidate with its boxes into training, whatever classes it has. */
  async function adoptCandidate() {
    if (!selectedFrame || selectedFrame.reviewStatus !== 'candidate' || !selectedFrame.annotations.length) return;
    const next = nextCandidate(candidates, selectedFrame);
    const previous = selectedFrame.id;
    if (next) setSelectedFrameID(next.id);
    try {
      await post('/api/review-candidate', { frameId: selectedFrame.id, decision: 'confirm' });
      setSelectedAnnotationID(null); setHistory([]); setFuture([]);
    } catch (error) { setSelectedFrameID(previous); setWorker((current) => current ? { ...current, error: String(error) } : current); }
  }
  async function skipCandidate() {
    if (!selectedFrame || selectedFrame.reviewStatus !== 'candidate') return;
    const next = nextCandidate(candidates, selectedFrame);
    const previous = selectedFrame.id;
    setSelectedFrameID(next?.id ?? null);
    try { await post('/api/remove-frame', { frameId: selectedFrame.id }); }
    catch (error) { setSelectedFrameID(previous); setWorker((current) => current ? { ...current, error: String(error) } : current); }
  }
  async function startIndependentValidation() {
    try { await post('/api/independent-validation', { model: modelSize, language, threshold: .12, framesPerVideo, compareModels: useEnsembleDisagreement }); }
    catch (error) { setWorker((current) => current ? { ...current, error: String(error) } : current); }
  }
  async function confirmIndependentCandidate() {
    if (!selectedFrame || selectedFrame.reviewStatus !== 'candidate') return;
    const next = nextCandidate(independentCandidates, selectedFrame);
    const previous = selectedFrame.id;
    if (next) setSelectedFrameID(next.id);
    try {
      await post('/api/review-candidate', { frameId: selectedFrame.id, decision: 'confirm' });
      setSelectedAnnotationID(null); setHistory([]); setFuture([]);
    } catch (error) { setSelectedFrameID(previous); setWorker((current) => current ? { ...current, error: String(error) } : current); }
  }

  function applyView(next: View) { viewRef.current = next; setZoom(next.zoom); setPan(next.pan); }
  /** Zoom by `factor` around a viewport-relative point (default: the viewport centre). */
  function zoomBy(factor: number, point?: Point) {
    if (!selectedFrame) return;
    const size = { width: selectedFrame.width, height: selectedFrame.height };
    const anchor = point ?? { x: viewportSize.width / 2, y: viewportSize.height / 2 };
    applyView(zoomAt(anchor, viewRef.current.zoom * factor, viewportSize, size, viewRef.current));
  }
  wheelHandler.current = (event: WheelEvent) => {
    event.preventDefault();
    const box = viewportNode.current?.getBoundingClientRect();
    if (!box) return;
    // The point under the mouse stays where it is, in every tool (also while "New box" is active).
    zoomBy(wheelFactor(event.deltaY, event.deltaMode), { x: event.clientX - box.left, y: event.clientY - box.top });
  };

  function framePoint(clientX: number, clientY: number) {
    if (!selectedFrame || !svgRef.current) return { x: 0, y: 0 };
    const matrix = svgRef.current.getScreenCTM();
    if (!matrix) return { x: 0, y: 0 };
    const point = new DOMPoint(clientX, clientY).matrixTransform(matrix.inverse());
    return { x: clamp(point.x, 0, selectedFrame.width), y: clamp(point.y, 0, selectedFrame.height) };
  }

  function displayedAnnotations() {
    if (!selectedFrame) return [];
    if (gesture?.type === 'move' || gesture?.type === 'resize') return selectedFrame.annotations.map((item) => item.id === gesture.current.id ? gesture.current : item);
    return selectedFrame.annotations;
  }

  function startPointer(event: React.PointerEvent<SVGSVGElement>) {
    pointers.current.set(event.pointerId, { x: event.clientX, y: event.clientY });
    event.currentTarget.setPointerCapture(event.pointerId);
    if (pointers.current.size >= 2) {
      const values = [...pointers.current.values()].slice(0, 2);
      pinch.current = { distance: Math.hypot(values[1].x - values[0].x, values[1].y - values[0].y), centerX: (values[0].x + values[1].x) / 2, centerY: (values[0].y + values[1].y) / 2, zoom, panX: pan.x, panY: pan.y };
      setGesture(null); return;
    }
    if (toolMode === 'pan') setGesture({ type: 'pan', pointerId: event.pointerId, startClientX: event.clientX, startClientY: event.clientY, startPanX: pan.x, startPanY: pan.y });
    else if (toolMode === 'draw') { const point = framePoint(event.clientX, event.clientY); setSelectedAnnotationID(null); setGesture({ type: 'draw', pointerId: event.pointerId, startX: point.x, startY: point.y, x: point.x, y: point.y, width: 0, height: 0 }); }
    else setSelectedAnnotationID(null);
  }

  function movePointer(event: React.PointerEvent<SVGSVGElement>) {
    if (pointers.current.has(event.pointerId)) pointers.current.set(event.pointerId, { x: event.clientX, y: event.clientY });
    if (pointers.current.size >= 2 && pinch.current) {
      const values = [...pointers.current.values()].slice(0, 2);
      const distance = Math.max(1, Math.hypot(values[1].x - values[0].x, values[1].y - values[0].y));
      const centerX = (values[0].x + values[1].x) / 2, centerY = (values[0].y + values[1].y) / 2;
      applyView({ zoom: clampZoom(pinch.current.zoom * distance / Math.max(1, pinch.current.distance)), pan: { x: pinch.current.panX + centerX - pinch.current.centerX, y: pinch.current.panY + centerY - pinch.current.centerY } }); return;
    }
    if (!gesture || gesture.pointerId !== event.pointerId || !selectedFrame) return;
    if (gesture.type === 'pan') { applyView({ zoom: viewRef.current.zoom, pan: { x: gesture.startPanX + event.clientX - gesture.startClientX, y: gesture.startPanY + event.clientY - gesture.startClientY } }); return; }
    const point = framePoint(event.clientX, event.clientY);
    if (gesture.type === 'draw') setGesture({ ...gesture, x: Math.min(gesture.startX, point.x), y: Math.min(gesture.startY, point.y), width: Math.abs(point.x - gesture.startX), height: Math.abs(point.y - gesture.startY) });
    else if (gesture.type === 'move') {
      const dx = point.x - gesture.startX, dy = point.y - gesture.startY;
      setGesture({ ...gesture, current: { ...gesture.annotation, x: clamp(gesture.annotation.x + dx, 0, selectedFrame.width - gesture.annotation.width), y: clamp(gesture.annotation.y + dy, 0, selectedFrame.height - gesture.annotation.height), source: 'manual' } });
    } else {
      const original = gesture.annotation;
      let left = original.x, top = original.y, right = original.x + original.width, bottom = original.y + original.height;
      if (gesture.handle.includes('w')) left = clamp(point.x, 0, right - 3); if (gesture.handle.includes('e')) right = clamp(point.x, left + 3, selectedFrame.width);
      if (gesture.handle.includes('n')) top = clamp(point.y, 0, bottom - 3); if (gesture.handle.includes('s')) bottom = clamp(point.y, top + 3, selectedFrame.height);
      setGesture({ ...gesture, current: { ...original, x: left, y: top, width: right - left, height: bottom - top, source: 'manual' } });
    }
  }

  async function endPointer(event: React.PointerEvent<SVGSVGElement>) {
    pointers.current.delete(event.pointerId); if (pointers.current.size < 2) pinch.current = null;
    try { event.currentTarget.releasePointerCapture(event.pointerId); } catch { /* already released */ }
    if (!gesture || gesture.pointerId !== event.pointerId || pointers.current.size > 0) return;
    if (gesture.type === 'draw' && gesture.width >= 3 && gesture.height >= 3 && selectedFrame) await commitAnnotations([...selectedFrame.annotations, { id: crypto.randomUUID(), category, x: gesture.x, y: gesture.y, width: gesture.width, height: gesture.height, source: 'manual' }]);
    else if ((gesture.type === 'move' || gesture.type === 'resize') && selectedFrame &&
      (['x', 'y', 'width', 'height'] as const).some((key) => gesture.current[key] !== gesture.annotation[key])) await commitAnnotations(selectedFrame.annotations.map((item) => item.id === gesture.current.id ? gesture.current : item));
    setGesture(null);
  }

  function startBox(event: React.PointerEvent<SVGGElement>, annotation: LocalAnnotation) {
    if (toolMode === 'pan') return;
    event.stopPropagation(); if (!svgRef.current) return;
    setSelectedAnnotationID(annotation.id); setMode('select');
    const point = framePoint(event.clientX, event.clientY); svgRef.current.setPointerCapture(event.pointerId); pointers.current.set(event.pointerId, { x: event.clientX, y: event.clientY });
    setGesture({ type: 'move', pointerId: event.pointerId, annotation: { ...annotation }, startX: point.x, startY: point.y, current: { ...annotation } });
  }
  function startResize(event: React.PointerEvent<SVGRectElement>, annotation: LocalAnnotation, handle: Handle) {
    event.stopPropagation(); if (!svgRef.current) return; setSelectedAnnotationID(annotation.id); svgRef.current.setPointerCapture(event.pointerId); pointers.current.set(event.pointerId, { x: event.clientX, y: event.clientY });
    setGesture({ type: 'resize', pointerId: event.pointerId, annotation: { ...annotation }, handle, current: { ...annotation } });
  }
  function toggleTraining() {
    const next = !trainingCollapsed;
    setTrainingCollapsed(next);
    try { window.localStorage.setItem('reco-training-collapsed-v1', next ? 'yes' : 'no'); } catch { /* optional preference */ }
  }
  async function changeCategory(nextCategory: string) {
    if (!categories.includes(nextCategory)) return;
    if (!selectedFrame || !selectedAnnotation) { setCategory(nextCategory); return; }
    if (nextCategory === selectedAnnotation.category) return;
    await commitAnnotations(selectedFrame.annotations.map((item) => item.id === selectedAnnotation.id
      ? { ...item, category: nextCategory, source: 'manual', confidence: null }
      : item));
  }
  async function removeSelected() { if (!selectedFrame || !selectedAnnotationID) return; await commitAnnotations(selectedFrame.annotations.filter((item) => item.id !== selectedAnnotationID)); setSelectedAnnotationID(null); }
  async function acceptAutomatic() { if (selectedFrame) await commitAnnotations(selectedFrame.annotations.map((item) => item.source === 'auto' ? { ...item, source: 'manual' } : item)); }
  async function rejectAutomatic() { if (!selectedFrame) return; await commitAnnotations(selectedFrame.annotations.filter((item) => item.source !== 'auto')); setSelectedAnnotationID(null); }
  async function undo() { if (!selectedFrame || !history.length) return; const previous = history[history.length - 1]; setHistory((items) => items.slice(0, -1)); setFuture((items) => [...items, cloneAnnotations(selectedFrame.annotations)].slice(-10)); await commitAnnotations(previous, false); }
  async function redo() { if (!selectedFrame || !future.length) return; const next = future[future.length - 1]; setFuture((items) => items.slice(0, -1)); setHistory((items) => [...items, cloneAnnotations(selectedFrame.annotations)].slice(-10)); await commitAnnotations(next, false); }
  // Next image with an unconfirmed automatic box after the selected one; wraps around at the end.
  function jumpToPendingAuto() {
    if (!pendingAutoFrames.length) return;
    const index = selectedFrame ? frames.findIndex((frame) => frame.id === selectedFrame.id) : -1;
    const next = frames.slice(index + 1).find(hasPendingAuto) ?? pendingAutoFrames[0];
    chooseFrame(next.id);
  }
  function chooseFrame(id: string) { setSelectedFrameID(id); applyView({ zoom: 1, pan: { x: 0, y: 0 } }); }

  /// The flagged frame to show after the current one leaves the review list.
  function nextFlaggedAfter(frameID: string) {
    const index = flaggedFrames.findIndex((frame) => frame.id === frameID);
    if (index < 0) return flaggedFrames[0] ?? null;
    return flaggedFrames[index + 1] ?? flaggedFrames[index - 1] ?? null;
  }
  function showFlagged(frameID: string | null) {
    setSelectedAnnotationID(null); setHistory([]); setFuture([]); setMode('select');
    if (frameID) chooseFrame(frameID);
  }
  async function decideConsistency(decision: 'accept' | 'reject' | 'edited', annotations?: ReviewAnnotation[]) {
    if (!selectedFrame) return;
    const next = nextFlaggedAfter(selectedFrame.id);
    try {
      await post('/api/consistency-review', { frameId: selectedFrame.id, decision, annotations });
      showFlagged(next?.id ?? null);
    } catch (error) { setWorker((current) => current ? { ...current, error: String(error) } : current); }
  }
  async function deleteFlaggedFrame() {
    if (!selectedFrame || isWorking) return;
    const next = nextFlaggedAfter(selectedFrame.id);
    try {
      await post('/api/remove-frame', { frameId: selectedFrame.id });
      showFlagged(next?.id ?? null);
    } catch (error) { setWorker((current) => current ? { ...current, error: String(error) } : current); }
  }
  const reviewing = Boolean(selectedFrame && isFlaggedForReview(selectedFrame) && selectedFrame.reviewStatus !== 'candidate');
  const reviewProposal = reviewing && selectedFrame ? consistencyProposal(selectedFrame) : null;
  const rl = reviewListText[language];

  const spaceKey = language === 'de' ? 'Leertaste' : language === 'es' ? 'Espacio' : language === 'fr' ? 'Espace' : 'Space';
  // Field outline per video (camera position); a project without any video keeps one default outline.
  const videoNames = [...new Set(frames.map((frame) => frame.videoName ?? ''))];
  const fieldFor = (video: string): FieldGeometry | null => {
    const perVideo = worker?.fieldGeometries ?? {};
    return perVideo[video] ?? (Object.keys(perVideo).length ? null : worker?.fieldGeometry ?? null);
  };
  const fieldFrame = selectedFrame ?? frames[0] ?? null;
  const shown = displayedAnnotations();
  const frameSize: Size = { width: selectedFrame?.width ?? 1, height: selectedFrame?.height ?? 1 };
  // One screen pixel in image pixels: labels and handles keep their on-screen size at every zoom.
  const px = screenPixels(1, viewportSize, frameSize, { zoom, pan });
  const labelStyle = { fontSize: 11 * px, strokeWidth: 3 * px } as React.CSSProperties;
  const autoOnFrame = selectedFrame?.annotations.filter((item) => item.source === 'auto').length ?? 0;
  const stats = worker?.stats ?? { frameCount: frames.length, annotatedFrames: frames.filter((frame) => frame.annotations.length).length, annotationCount: frames.reduce((sum, frame) => sum + frame.annotations.length, 0), automaticCount: 0, classes: [] };
  const hardware = worker?.hardware;
  const acceleratorText = (accelerator: NonNullable<WorkerStatus['hardware']>['accelerator']) => {
    switch (accelerator.kind) {
      case 'apple-gpu': return t.acceleratorAppleGpu;
      case 'cuda': return t.acceleratorCuda(accelerator.gpuName);
      case 'cpu-no-cuda': return t.acceleratorCpuNoCuda;
      case 'cpu-directml': return t.acceleratorDirectml(accelerator.gpuName);
      case 'rocm-directml': return rocmText[language].accelerator(accelerator.gpuName);
      case 'cuda-pending': return t.acceleratorCudaPending(accelerator.gpuName);
      default: return t.acceleratorCpu;
    }
  };
  const hardwareText = hardware ? `${acceleratorText(hardware.accelerator)} · ${hardware.memoryGB ?? '?'} GB · ${hardware.cpuCores} CPU` : t.localHardware;
  const validationScore = worker?.lastTraining ? Object.entries(worker.lastTraining.validationMetrics ?? {}).find(([key]) => key.includes('mAP_50_95'))?.[1] : undefined;
  const benchmarkLabel = language === 'de' ? 'Modelle testen' : language === 'es' ? 'Probar modelos' : language === 'fr' ? 'Tester les modèles' : 'Test models';
  const trainingLabel = language === 'de' ? 'Training' : language === 'es' ? 'Entrenamiento' : language === 'fr' ? 'Entraînement' : 'Training';
  const simulationLabel = language === 'de' ? 'Balltracking simulieren' : language === 'es' ? 'Simular seguimiento del balón' : language === 'fr' ? 'Simuler le suivi du ballon' : 'Simulate ball tracking';

  return <main className="preview-page"><HintLayer enabled={hintsEnabled} />
    <header className="preview-header">
      <div className="brand-block"><div className="brand-mark" aria-hidden="true">R</div><div><h1>Reco Trainer <button data-hint={h.whatsNew} type="button" className="version-button" onClick={() => setWhatsNewOpen(true)}>{CURRENT_VERSION}</button>{RELEASE_CHANNEL === 'beta' && <span className="beta-badge" data-hint={channelText[language].badge}>{channelText[language].beta}</span>}</h1><p>{t.preview}</p></div></div>
      <div className="switches"><div className="segmented" role="group" aria-label={t.platformLabel}>{(['mac', 'windows', 'linux'] as Platform[]).map((item) => <button data-hint={h.platform} type="button" key={item} className={platform === item ? 'active' : ''} onClick={() => setPlatform(item)}>{item === 'mac' ? 'macOS' : item === 'windows' ? 'Windows' : 'Linux'}</button>)}</div><button type="button" data-hint={hintsEnabled ? h.toggleOn : h.toggleOff} className={hintsEnabled ? 'hints-toggle active' : 'hints-toggle'} aria-pressed={hintsEnabled} onClick={toggleHints}>💬 {h.toggle}</button>{!inLauncher && <button type="button" data-hint={betaUpdates ? channelText[language].on : channelText[language].off} className={betaUpdates ? 'hints-toggle active' : 'hints-toggle'} aria-pressed={betaUpdates} onClick={toggleBetaUpdates}>🧪 {channelText[language].beta}</button>}<div className="segmented language-switch" role="group" aria-label={t.languageLabel}>{(['de', 'en', 'es', 'fr'] as Language[]).map((item) => <button data-hint={h.language} type="button" key={item} className={language === item ? 'active' : ''} onClick={() => chooseLanguage(item)}>{item.toUpperCase()}</button>)}</div></div>
      <div className="header-actions"><button data-hint={workspaceView === 'benchmark' ? h.viewBack : h.viewBenchmark} type="button" className={workspaceView === 'benchmark' ? 'walkthrough-launch active-view' : 'walkthrough-launch'} onClick={() => setWorkspaceView((view) => view === 'benchmark' ? 'training' : 'benchmark')}>{workspaceView === 'benchmark' ? `← ${trainingLabel}` : `◇ ${benchmarkLabel}`}</button><button data-hint={workspaceView === 'simulation' ? h.viewBack : h.viewSimulation} type="button" className={workspaceView === 'simulation' ? 'walkthrough-launch active-view' : 'walkthrough-launch'} onClick={() => setWorkspaceView((view) => view === 'simulation' ? 'training' : 'simulation')}>{workspaceView === 'simulation' ? `← ${trainingLabel}` : `◎ ${simulationLabel}`}</button><button data-hint={workspaceView === 'augment' ? h.viewBack : h.viewAugment} type="button" className={workspaceView === 'augment' ? 'walkthrough-launch active-view' : 'walkthrough-launch'} onClick={() => setWorkspaceView((view) => view === 'augment' ? 'training' : 'augment')}>{workspaceView === 'augment' ? `← ${trainingLabel}` : '✦ Augmentation Studio'}</button><button data-hint={h.help} type="button" className="walkthrough-launch" onClick={() => setOnboardingChoiceOpen(true)}>? {t.help}</button><div className="local-note"><span>●</span>{t.note}</div></div>
    </header>
    {channelNote && <div className="update-banner"><span>🧪 {channelNote.kind === 'off' ? channelText[language].offNote : channelText[language].backToStable(channelNote.version)}</span><button data-hint={h.dismiss} type="button" className="update-banner-dismiss" onClick={() => setChannelNote(null)}>{t.close}</button></div>}
    {availableUpdate && availableUpdate.version !== dismissedUpdateVersion && <div className="update-banner"><span>⬇ {availableUpdate.beta ? channelText[language].available(availableUpdate.version) : t.updateAvailable(availableUpdate.version)}</span><a href={availableUpdate.url} target="_blank" rel="noreferrer" className="update-banner-download">{t.updateDownload}</a><button data-hint={h.dismiss} type="button" className="update-banner-dismiss" onClick={() => dismissUpdate(availableUpdate.version)}>{t.updateDismiss}</button></div>}
    {framesReady && fieldFrame && !fieldFor(fieldFrame.videoName) && !fieldNudgeDismissed && <div className="field-nudge"><span>🏟 {x.fieldNudge}</span><button data-hint={h.field} type="button" className="field-nudge-action" onClick={() => setFieldEditorOpen(true)}>{x.fieldSet}</button><button data-hint={h.dismiss} type="button" className="update-banner-dismiss" onClick={dismissFieldNudge}>{x.notNow}</button></div>}
    <section className="preview-stage" aria-label={`${platform} Vorschau`}><div className={`app-window platform-${platform}`}><div className="app-body">
      <aside className="app-sidebar">
        <section className="side-section"><label>1 · {t.sport}</label><select aria-label={t.sport} value={sport} onChange={(event) => { const next = event.target.value as Sport; setSport(next); setCategory(next === 'hockey' ? 'puck' : 'ball'); setAutoLabelCategories([next === 'hockey' ? 'puck' : 'ball']); }}><option value="basketball">Basketball</option><option value="football">{t.football}</option><option value="futsal">Futsal</option><option value="handball">Handball</option><option value="hockey">Hockey</option><option value="rugby">Rugby</option><option value="lacrosse">Lacrosse</option><option value="american_football">{t.americanFootball}</option></select>{platform !== 'mac' && <small className="preview-only">{t.previewOnly}</small>}</section>
        <section className="side-section"><label>2 · {t.videos}</label><button data-hint={h.chooseFolder} type="button" className="secondary-button folder-button" onClick={chooseFolder} disabled={!workerOnline || isWorking}>▣&nbsp; {t.choose}</button><button data-hint={h.importDataset} type="button" className="secondary-button folder-button" onClick={() => void runML('/api/import-labels', { sport })} disabled={!workerOnline || isWorking || !folderName}>⇪&nbsp; {x.importDataset}</button><span className={folderName ? 'fake-path selected' : 'fake-path'}>{worker?.selectedFolder || t.noFolder}</span>{worker?.folderEmpty && !framesReady && <p className="folder-empty-hint" role="status">{h.folderEmpty}</p>}<label className="frame-count-label" htmlFor="frames-per-video">{ft.count}</label><input id="frames-per-video" className="frame-count-input" type="number" min="0" max="5000" step="20" value={framesPerVideo} disabled={isWorking} onChange={(event) => setFramesPerVideo(clamp(Number(event.target.value) || 4, 4, 5000))} /><small className="frame-count-hint">{ft.countHint}</small><button data-hint={h.prepare} type="button" className="primary-button" onClick={preparePreview} disabled={!folderName || isWorking}>{isWorking && ['scanning', 'extracting'].includes(worker?.operation ?? '') ? t.analyzing : framesReady ? t.refresh : t.analyze}</button>{folderName && <small className="folder-safety">{t.folderReady}</small>}{!workerOnline && <small className="worker-offline">{t.offline}</small>}</section>
        <section className={`side-section active-learning-section${trainedModel ? ' next-step' : ''}`}><label>{at.title}</label><button data-hint={h.activeLearning} type="button" className={trainedModel && !candidates.length ? 'primary-button' : 'secondary-button'} onClick={() => withFieldOffer(() => void startActiveLearning())} disabled={!framesReady || isWorking}>＋ {at.start}</button><small>{at.detail}</small>{trainedModel && !candidates.length && <small className="next-step-note">{at.nextStep}</small>}{candidates.length > 0 && <strong>{candidates.length} {at.queue}</strong>}</section>
        <section className="side-section active-learning-section"><label>{at.independentTitle}</label><button data-hint={h.independent} type="button" className="secondary-button" onClick={() => withFieldOffer(() => void startIndependentValidation())} disabled={!framesReady || isWorking}>＋ {at.independentStart}</button><small>{at.independentDetail}</small>{independentCandidates.length > 0 && <strong>{independentCandidates.length} {at.independentQueue}</strong>}</section>
        <section className="side-section frames-section"><label>3 · {t.images}</label>{flaggedFrames.length > 0 && <div className="flagged-tools"><button data-hint={h.reviewFlagged} type="button" className="secondary-button" onClick={() => showFlagged(reviewing && selectedFrame ? selectedFrame.id : flaggedFrames[0].id)} disabled={isWorking}>⚠️ {rl.review(flaggedFrames.length)}</button><label className="cuda-toggle" data-hint={h.flaggedOnly}><input type="checkbox" checked={flaggedOnly} onChange={(event) => setFlaggedOnly(event.target.checked)} />{rl.only}</label></div>}{framesReady && <SplitFilter language={language} splits={worker?.splits} frameIds={frames.map((frame) => frame.id)} autoCount={pendingAutoFrames.length} unlabelledCount={removableUnlabelled.length} adoptable={adoptableCandidates.length} adoptText={{ label: adoptLabel(language).all, hint: adoptLabel(language).allHint }} onAdopt={() => void adoptAllCandidates()} value={effectiveFilter} onChange={setSplitFilter} onNextAuto={jumpToPendingAuto} onRemoveUnlabelled={() => void removeUnlabelledFrames()} />}{framesReady && <FrameFilters language={language} classes={projectClasses} expected={expected} incompleteCount={incompleteIds.size} refine={refine} shown={listedFrames.length} total={frames.length} onChange={setRefine} />}{framesReady && <VideoRoles language={language} frames={frames} splits={worker?.splits} videoRoles={worker?.videoRoles} busy={isWorking} onChange={(videoID, role) => void chooseVideoRole(videoID, role)} />}<div className="frame-list">{framesReady ? listedFrames.map((frame) => <button data-hint={h.frame} type="button" className={`${selectedFrame?.id === frame.id ? 'frame active' : 'frame'} ${frame.reviewStatus === 'candidate' ? 'candidate' : ''}`} key={frame.id} onClick={() => chooseFrame(frame.id)}><img className="frame-thumb" src={`${api}/api/frame?id=${encodeURIComponent(frame.id)}`} alt="" loading="lazy" decoding="async" />{isFlaggedForReview(frame) && <span className="frame-flag" data-hint={(frame.reviewFlags ?? []).map(reviewFlagLabel).join(', ')}>⚠️</span>}<span>{frame.videoName}<small>{String(Math.floor(frame.timestamp / 60)).padStart(2, '0')}:{String(Math.floor(frame.timestamp % 60)).padStart(2, '0')} · {frame.annotations.length}<ClassDots names={projectClasses} colorOf={categoryColor} present={frame.annotations} />{frame.reviewStatus === 'candidate' ? ` · ${frame.heldOut ? at.independentQueue : at.queue}` : ''}{roleOf(worker?.splits, frame.id) ? <em className={`frame-role split-${roleOf(worker?.splits, frame.id)}`}>{splitText[language].roles[roleOf(worker?.splits, frame.id)!]}</em> : null}</small></span></button>) : <p className="empty-frames">{worker?.message || t.emptyFrames}</p>}</div></section>
        <div className="privacy-lock"><span>●</span> {t.privacy}</div>
      </aside>
      {workspaceView === 'augment' ? <AugmentationStudio language={language} api={api} busy={isWorking} modelSize={modelSize} post={post} projectKey={`${worker?.projectRoot ?? ''}|${worker?.mlReady ? 1 : 0}`} /> : workspaceView === 'benchmark' ? <BenchmarkPanel language={language} busy={isWorking} operation={worker?.operation} progress={worker?.progress ?? 0} message={worker?.message} error={worker?.error} log={worker?.log} frameCount={stats.frameCount} automaticCount={stats.automaticCount} sport={worker?.sport ?? sport} sportLabel={sportName} models={worker?.modelLibrary?.packages ?? []} benchmark={worker?.benchmark} post={post} /> : workspaceView === 'simulation' ? <BallTrackingPlayer language={language} api={api} busy={isWorking} operation={worker?.operation} progress={worker?.progress ?? 0} message={worker?.message} error={worker?.error} stage={worker?.stage} simulation={worker?.simulation} simulationB={worker?.simulationB} models={worker?.modelLibrary?.packages ?? []} modelSize={modelSize} sport={worker?.sport ?? sport} projectKey={worker?.projectRoot ?? ''} post={post} /> : <section className={`workspace ${framesReady ? '' : 'empty-workspace'}`}>
        {framesReady && <div className="annotation-toolbar"><div className="tool-group"><button data-hint={h.select} type="button" className={mode === 'select' ? 'active' : ''} onClick={() => setMode('select')}>⌖ {t.select}</button><button data-hint={h.draw} type="button" className={mode === 'draw' ? (spaceHeld ? 'active resting' : 'active') : ''} onClick={() => { setSelectedAnnotationID(null); setMode('draw'); }}>＋ {t.draw} <kbd>B</kbd></button><button data-hint={h.pan} type="button" className={toolMode === 'pan' ? 'active' : ''} onClick={() => setMode('pan')}>↔ {t.pan} <kbd>{spaceKey}</kbd></button></div><label htmlFor="category">{selectedAnnotation ? et.selectedClass : t.annotate}</label><span className="category-swatch" style={{ background: categoryColor(selectedAnnotation?.category ?? category) }} aria-hidden="true" /><select id="category" data-hint={et.changeClass} value={selectedAnnotation?.category ?? category} onChange={(event) => void changeCategory(event.target.value)}>{categories.map((item, index) => <option value={item} key={item}>{index < 9 ? `${categoryName(item)} (${index + 1})` : categoryName(item)}</option>)}</select><div className="edit-actions"><button data-hint={h.undo} type="button" onClick={() => void undo()} disabled={!history.length} aria-label={t.undo}>↶</button><button data-hint={h.redo} type="button" onClick={() => void redo()} disabled={!future.length} aria-label={t.redo}>↷</button><button data-hint={h.removeBox} type="button" onClick={() => void removeSelected()} disabled={!selectedAnnotation}>{t.remove}</button>{autoOnFrame > 0 && <><button data-hint={h.accept} type="button" className="accept" onClick={() => void acceptAutomatic()}>{t.accept}</button><button data-hint={h.reject} type="button" className="reject" onClick={() => void rejectAutomatic()}>{t.reject}</button></>}</div></div>}
        <div className={`editor-shell ${framesReady ? 'video-ready' : ''}`}>
          {selectedFrame ? <div ref={viewportRef} className="local-frame-viewport"><svg ref={svgRef} className={`local-frame-canvas mode-${toolMode}`} viewBox={frameViewBox(viewportSize, frameSize, { zoom, pan })} preserveAspectRatio="xMinYMin meet" aria-label={`${selectedFrame.videoName} ${selectedFrame.timestamp.toFixed(1)}s`} onPointerDown={startPointer} onPointerMove={movePointer} onPointerUp={(event) => void endPointer(event)} onPointerCancel={(event) => void endPointer(event)}><image className={px < .34 ? 'local-frame-image pixelated' : 'local-frame-image'} href={`${api}/api/frame?id=${encodeURIComponent(selectedFrame.id)}`} x={0} y={0} width={selectedFrame.width} height={selectedFrame.height} preserveAspectRatio="none" />
            {shown.map((box) => <g key={box.id} className={`annotation-box ${box.source === 'auto' ? 'automatic' : ''} ${selectedAnnotationID === box.id ? 'selected' : ''}`} style={{ '--box-color': categoryColor(box.category) } as React.CSSProperties} onPointerDown={(event) => startBox(event, box)} role="button" tabIndex={0} aria-label={categoryName(box.category)} aria-pressed={selectedAnnotationID === box.id} onKeyDown={(event) => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); event.stopPropagation(); setSelectedAnnotationID(box.id); setMode('select'); } }}><rect x={box.x} y={box.y} width={box.width} height={box.height} /><text x={box.x} y={Math.max(12 * px, box.y - 4 * px)} style={labelStyle}>{categoryName(box.category)}{box.confidence != null ? ` ${Math.round(box.confidence * 100)}%` : ''}</text>{selectedAnnotationID === box.id && (['nw', 'ne', 'sw', 'se'] as Handle[]).map((handle) => { const size = 9 * px; const cx = handle.includes('w') ? box.x : box.x + box.width; const cy = handle.includes('n') ? box.y : box.y + box.height; return <rect key={handle} className={`resize-handle handle-${handle}`} x={cx - size / 2} y={cy - size / 2} width={size} height={size} onPointerDown={(event) => startResize(event, box, handle)} />; })}</g>)}
            {gesture?.type === 'draw' && <rect className="draft-box" x={gesture.x} y={gesture.y} width={gesture.width} height={gesture.height} />}
            {reviewProposal && selectedFrame.annotations.filter((box) => reviewProposal.remove.has(box.id)).map((box) => <rect key={`remove-${box.id}`} className="suggest-remove" x={box.x} y={box.y} width={box.width} height={box.height} />)}
            {reviewProposal && reviewProposal.add.map((box) => <g key={box.id} className="suggest-add"><rect x={box.x} y={box.y} width={box.width} height={box.height} /><text x={box.x} y={Math.max(12 * px, box.y - 4 * px)} style={labelStyle}>+ {categoryName(box.category)}{box.confidence != null ? ` ${Math.round(box.confidence * 100)}%` : ''}</text></g>)}
          </svg></div> : <div className="empty-video-viewport"><strong>{sportName}</strong></div>}
          {framesReady && <div className="editor-controls"><button data-hint={h.previous} type="button" onClick={() => navFrames[navIndex - 1] && chooseFrame(navFrames[navIndex - 1].id)} disabled={!navFrames[navIndex - 1]}>←</button><strong>{navIndex + 1} / {navFrames.length}</strong><button data-hint={h.next} type="button" onClick={() => navFrames[navIndex + 1] && chooseFrame(navFrames[navIndex + 1].id)} disabled={!navFrames[navIndex + 1]}>→</button><span className="instruction">{t.drag}</span>{selectedFrame && selectedFrame.reviewStatus === 'candidate' && !selectedFrame.heldOut && selectedFrame.annotations.length > 0 && <button data-hint={adoptLabel(language).hint} type="button" className="candidate-yes" onClick={() => void adoptCandidate()} disabled={isWorking}>✓ {adoptLabel(language).label}</button>}{selectedFrame && !selectedFrame.annotations.length && selectedFrame.reviewStatus !== 'candidate' && selectedFrame.reviewStatus !== 'reviewed' && <button data-hint={selectedFrame.emptyConfirmed ? h.emptyUndo : h.empty} type="button" className={selectedFrame.emptyConfirmed ? 'empty-frame confirmed' : 'empty-frame'} aria-pressed={Boolean(selectedFrame.emptyConfirmed)} onClick={() => void toggleEmpty()} disabled={isWorking}>{selectedFrame.emptyConfirmed ? `✓ ${ft.emptyDone}` : ft.empty}</button>}<button data-hint={h.removeFrame} type="button" className="remove-frame" onClick={() => void removeFrame()} disabled={isWorking}>⌫ {ft.remove}</button><div className="zoom-controls"><button data-hint={h.zoomOut} type="button" onClick={() => zoomBy(steppedZoom(viewRef.current.zoom, -1) / viewRef.current.zoom)} disabled={zoom <= MIN_ZOOM}>−</button><strong>{zoomLabel(zoom)}</strong><button data-hint={h.zoomIn} type="button" onClick={() => zoomBy(steppedZoom(viewRef.current.zoom, 1) / viewRef.current.zoom)} disabled={zoom >= MAX_ZOOM}>+</button><button data-hint={h.resetView} type="button" className="reset" onClick={() => applyView({ zoom: 1, pan: { x: 0, y: 0 } })}>{t.reset}</button></div></div>}
        </div>
        {reviewing && selectedFrame && <ConsistencyReview language={language} frame={selectedFrame} position={flaggedFrames.findIndex((frame) => frame.id === selectedFrame.id) + 1} total={flaggedFrames.length} missingSuggestions={flaggedFrames.filter((frame) => !frame.consistencySuggestion).length} busy={isWorking} flagLabel={reviewFlagLabel} onDecision={(decision, annotations) => void decideConsistency(decision, annotations)} onDelete={() => void deleteFlaggedFrame()} onSkip={() => { const next = nextFlaggedAfter(selectedFrame.id); if (next) showFlagged(next.id); }} onEdit={() => setMode('select')} onSuggest={() => void runML('/api/consistency-suggest', { tier: advanced.tier })} />}
        {selectedFrame?.reviewStatus === 'candidate' && selectedFrame.heldOut && <section className="candidate-review independent-review"><div><strong>{at.independentReview}: {independentCandidates.indexOf(selectedFrame) + 1} / {independentCandidates.length}</strong><small>{at.independentHint}</small></div><button data-hint={h.confirmIndependent} type="button" className="candidate-yes" onClick={() => void confirmIndependentCandidate()}>✓ {at.independentConfirm}</button><button data-hint={h.skip} type="button" onClick={() => void skipCandidate()}>{at.skip}</button>{selectedFrame.annotations.length > 0 && <button data-hint={adoptLabel(language).hint} type="button" className="candidate-yes" onClick={() => void adoptCandidate()}>✓ {adoptLabel(language).label}</button>}</section>}
        {selectedFrame?.reviewStatus === 'candidate' && !selectedFrame.heldOut && <section className="candidate-review"><div><strong>{at.queue}: {candidates.indexOf(selectedFrame) + 1} / {candidates.length}</strong><small>{at.needsBox} {at.hint}</small></div><button data-hint={h.ball} type="button" className="candidate-yes" onClick={() => void reviewCandidate('ball')}>✓ {at.ball}</button><button data-hint={h.noBall} type="button" className="candidate-no" onClick={() => void reviewCandidate('no-ball')}>× {at.noBall}</button><button data-hint={h.correct} type="button" onClick={() => { setSelectedAnnotationID(null); setMode('draw'); }}>⌖ {at.correct}</button><button data-hint={h.skip} type="button" onClick={() => void skipCandidate()}>{at.skip}</button></section>}
        {framesReady && <section className={`training-card ${trainingCollapsed ? 'collapsed' : ''}`}>
          <button data-hint={trainingCollapsed ? et.expand : et.collapse} type="button" className="training-toggle" aria-expanded={!trainingCollapsed} aria-controls="training-panel" onClick={toggleTraining}><span aria-hidden="true">{trainingCollapsed ? '▸' : '▾'}</span> {trainingCollapsed ? et.expand : et.collapse}</button>
          <div id="training-panel" hidden={trainingCollapsed}>
          <div className="training-topline"><div><strong>4 · {t.improve}</strong><select className="model-select" aria-label={t.improve} value={modelSize} onChange={(event) => setModelSize(event.target.value as ModelSize)}><option value="nano">RF-DETR Nano</option><option value="small">RF-DETR Small</option><option value="medium">RF-DETR Medium</option><option value="large">RF-DETR Large</option></select><label className="epochs-field">{t.epochs} <input type="number" min={1} max={200} value={epochs} onChange={(event) => setEpochs(Math.max(1, Math.min(200, Number(event.target.value) || 1)))} /></label></div><span className="hardware-pill">◆ {hardwareText}</span></div>
          <div className="dataset-summary"><span><strong>{stats.annotatedFrames}/{stats.frameCount}</strong>{t.marked}</span>{stats.unconfirmedEmpty ? <span className="attention"><strong>{stats.unconfirmedEmpty}</strong>{ft.unconfirmed}</span> : null}<span><strong>{stats.annotationCount}</strong>{t.boxes}</span><span className={stats.automaticCount ? 'attention' : ''}><strong>{stats.automaticCount}</strong>{t.pending}</span><span><strong>{worker?.lastTraining ? `${worker.lastTraining.model} · ${worker.lastTraining.device.toUpperCase()}${validationScore != null ? ` · ${Math.round(validationScore * 1000) / 10}% mAP` : ''}` : '–'}</strong>{worker?.lastTraining ? `${t.validation} · ${worker.lastTraining.independentTest ? t.testGood : t.testWeak}` : t.noTraining}</span></div>
          <div className="training-controls"><AdvancedOptions language={language} tierInfo={worker?.hardwareTier} registry={worker?.modelRegistry ?? []} settings={advanced} onChange={changeAdvanced} /><label>{t.confidence} <strong>{Math.round(threshold * 100)}%</strong><input type="range" min="0.05" max="0.90" step="0.05" value={threshold} onChange={(event) => setThreshold(Number(event.target.value))} /></label><div className="auto-label-categories">{categories.map((item) => <label key={item} className="auto-label-category-toggle"><input type="checkbox" checked={autoLabelCategories.includes(item)} onChange={() => setAutoLabelCategories((current) => current.includes(item) ? current.filter((entry) => entry !== item) : [...current, item])} />{categoryName(item)}</label>)}</div><label className="cuda-toggle" data-hint={t.ensembleToggleHint}><input type="checkbox" checked={useEnsembleDisagreement} onChange={(event) => setUseEnsembleDisagreement(event.target.checked)} />{t.ensembleToggle}</label><label className="cuda-toggle" data-hint={t.freshStartHint}><input type="checkbox" checked={trainFreshStart} onChange={(event) => setTrainFreshStart(event.target.checked)} />{t.freshStart}</label><label className="cuda-toggle" data-hint={x.anonTrainHint}>{x.anonTrain}<select value={anonymizeFraction} onChange={(event) => setAnonymizeFraction(Number(event.target.value))} disabled={!worker?.mlReady}>{[0, 0.1, 0.25, 0.5].map((value) => <option key={value} value={value}>{value === 0 ? x.anonTrainOff : `${Math.round(value * 100)} %`}</option>)}</select></label><div className="training-actions"><label className="cuda-toggle" data-hint={t.cudaToggleHint}><input type="checkbox" checked={useCuda} onChange={(event) => { setUseCuda(event.target.checked); window.localStorage.setItem('reco-use-cuda-v1', event.target.checked ? 'yes' : 'no'); }} />{t.cudaToggle}</label><button data-hint={h.setup} type="button" className="secondary-button" onClick={() => void runML('/api/setup', { useCuda })} disabled={isWorking}>{t.setup}</button>{worker?.gpu?.offer && <button data-hint={h.gpuTest} type="button" className="secondary-button" onClick={() => void runML('/api/gpu-choice', { choice: 'yes' })} disabled={isWorking}>{gpuText[language].test}</button>}{worker?.rocm && !worker.rocm.ready && <button data-hint={rocmText[language].setupHint} type="button" className="secondary-button" onClick={() => { if (window.confirm(rocmText[language].confirm(worker.rocm?.card || 'AMD'))) void runML('/api/rocm-setup'); }} disabled={isWorking || !worker.mlReady}>{rocmText[language].setup}</button>}{worker?.rocm?.ready && <label className="cuda-toggle" data-hint={rocmText[language].toggleHint}><input type="checkbox" checked={worker.rocm.enabled} disabled={isWorking} onChange={(event) => void runML('/api/rocm-enabled', { enabled: event.target.checked })} />{rocmText[language].toggle}</label>}<button data-hint={h.field} type="button" className="secondary-button" onClick={() => setFieldEditorOpen(true)} disabled={isWorking || !framesReady}>{fieldFrame && fieldFor(fieldFrame.videoName) ? x.fieldEdit : x.fieldSet}</button><button data-hint={h.auto} type="button" className="secondary-button" onClick={() => withFieldOffer(() => void runML('/api/autolabel', { categories: autoLabelCategories, compareModels: useEnsembleDisagreement, tier: advanced.tier, teacher: advanced.teacher, refineMethod: advanced.refineMethod }))} disabled={isWorking || !autoLabelCategories.length}>{t.auto}: {autoLabelCategories.map(categoryName).join(', ')}</button><button data-hint={h.consistency} type="button" className="secondary-button" onClick={() => setConsistencyOpen(true)} disabled={isWorking || !framesReady || !worker?.mlReady}>{x.consistency}</button><button data-hint={h.refine} type="button" className="secondary-button" onClick={() => void runML('/api/refine-boxes', { tier: advanced.tier, refineMethod: advanced.refineMethod })} disabled={isWorking || !framesReady}>{x.refine}</button><button data-hint={h.train} type="button" className="primary-button" onClick={() => setTrainDialogOpen(true)} disabled={isWorking}>{t.train}</button><button data-hint={recoExportText[language].buttonHint} type="button" className="secondary-button" onClick={() => setRecoExportOpen(true)} disabled={isWorking || !worker?.mlReady}>{recoExportText[language].button}</button><button data-hint={h.onnx} type="button" className="secondary-button" onClick={() => void runML('/api/export-onnx')} disabled={isWorking}>{x.onnx}</button><button data-hint={worker?.platform && worker.platform !== 'Darwin' ? h.coremlMacOnly : h.coreml} type="button" className="secondary-button" onClick={() => void runML('/api/export-coreml')} disabled={isWorking || (!!worker?.platform && worker.platform !== 'Darwin')}>{x.coreml}</button><button data-hint={h.share} type="button" className="secondary-button" onClick={() => void createPackage()} disabled={isWorking}>{t.share}</button><button data-hint={h.exportDataset} type="button" className="secondary-button" onClick={() => setExportOpen(true)} disabled={!framesReady}>{x.exportDataset}</button><button data-hint={h.importModel} type="button" className="secondary-button" onClick={() => void runML('/api/import-model')} disabled={isWorking || !folderName}>{t.importModel}</button><button data-hint={h.importOnnx} type="button" className="secondary-button" onClick={() => setOnnxForm({ name: '', classNames: '', inputSize: 640, license: '' })} disabled={isWorking || !framesReady}>{x.importOnnx}</button><button data-hint={h.importLabels} type="button" className="secondary-button" onClick={() => void runML('/api/import-labels')} disabled={isWorking || !framesReady}>{x.importLabels}</button><button data-hint={h.importLabelsCandidates} type="button" className="secondary-button" onClick={() => void runML('/api/import-labels', { candidates: true })} disabled={isWorking || !framesReady}>{x.importLabels}: {x.importLabelsCandidates}</button></div></div>
          {worker?.projectRoot && <div className="training-folder-row"><button data-hint={h.showFolder} type="button" className="secondary-button" onClick={() => void revealTrainingFolder()}>{x.showFolder}</button><code>frames · dataset · runs · exports · backups · benchmarks · models · inbox</code></div>}
          <div className="exchange-status"><strong>{t.activeModel}:</strong> {activeModel ? `${activeModel.packageID} · ${activeModel.modelSize.toUpperCase()} · ${activeModel.classes.map(categoryName).join(', ')}` : t.noModel}{activeModel?.description && <span className="package-description">{t.packageDescriptionGeneric}</span>}<small>{t.trustWarning}</small></div>
          <BatchReportPanel language={language} api={api} busy={isWorking} onApply={setThreshold} /><section className="model-library"><strong>{modelUi.title}</strong><button data-hint={hubLabels[language].openHint} type="button" className="secondary-button hub-open" disabled={isWorking} onClick={() => setHubOpen(true)}>{hubLabels[language].open}</button>{!(worker?.modelLibrary?.packages ?? []).length && <p className="train-note">{hubLabels[language].empty}</p>}<div className="model-library-list">{(worker?.modelLibrary?.packages ?? []).map((model) => <article key={model.packageID} className={model.isActive ? 'active' : ''}><div><b>{model.displayName || model.packageID}</b><small>{model.modelSize.toUpperCase()} · {model.testScore != null ? `${t.testMap} ${model.testScore.toFixed(4)}` : model.validationScore != null ? `${t.valMap} ${model.validationScore.toFixed(4)}` : t.noMapYet}</small><code>{model.packageID}</code></div><span>{model.isActive && <em>{modelUi.active}</em>}{model.isBest && <em>{modelUi.best}</em>}</span><button data-hint={h.activate} type="button" disabled={isWorking || model.isActive} onClick={() => void post('/api/activate-model', { packageID: model.packageID, language })}>{modelUi.activate}</button>{worker?.hubUploadReady && model.source !== 'hub' && (['nano', 'small', 'medium'].includes(model.modelSize) || (model.source === 'local-training' && ['yolo-nano', 'yolo-small', 'yolo-medium'].includes(model.modelSize))) && <button data-hint={hubLabels[language].shareHint} type="button" disabled={isWorking} onClick={() => setHubSharing(model.packageID)}>{hubLabels[language].share}</button>}<button data-hint={h.rename} type="button" disabled={isWorking} onClick={() => { const name = window.prompt(modelUi.prompt, model.displayName || ''); if (name?.trim()) void post('/api/rename-model', { packageID: model.packageID, name: name.trim(), language }); }}>{modelUi.rename}</button><button data-hint={h.deleteModel} type="button" className="danger" disabled={isWorking || model.isActive} onClick={() => { if (window.confirm(modelUi.confirm)) void post('/api/delete-model', { packageID: model.packageID, language }); }}>{modelUi.remove}</button></article>)}</div></section>
          <div className="progress-row"><span style={{ width: `${Math.max(worker?.progress ?? 0, .02) * 100}%` }} /><i>{worker?.error || worker?.message || t.localReady}</i></div>{worker?.log && <details className="worker-details"><summary>Protokoll / Log</summary><pre className="worker-log">{worker.log}</pre></details>}
          </div>
        </section>}
      </section>}
    </div></div></section>
    {languagePromptOpen && <div className="walkthrough-backdrop language-backdrop"><section className="language-dialog" role="dialog" aria-modal="true" aria-labelledby="language-title"><div className="language-globe" aria-hidden="true">文</div><h2 id="language-title">Sprache wählen · Choose your language</h2><p>Elige tu idioma · Choisissez votre langue</p><div className="language-choices">{([['de', 'Deutsch'], ['en', 'English'], ['es', 'Español'], ['fr', 'Français']] as [Language, string][]).map(([code, label]) => <button data-hint={h.language} type="button" key={code} onClick={() => chooseLanguage(code)}><strong>{label}</strong><span>{code.toUpperCase()} <b aria-hidden="true">→</b></span></button>)}</div><small>Videos and images always remain on this computer.</small></section></div>}
    {hubOpen && <HubDialog language={language} api={api} version={CURRENT_VERSION} current={modelSize} busy={isWorking} onClose={() => setHubOpen(false)} onInstall={(size, id, yoloLicenseAccepted) => { setHubOpen(false); void post('/api/hub-install', { size, id, language, ...(yoloLicenseAccepted ? { yoloLicenseAccepted } : {}) }); }} />}
    {hubSharing && <HubShareDialog language={language} yolo={String(hubSharing).includes('yolo-')} onCancel={() => setHubSharing(null)} onShare={(details) => { const packageID = hubSharing; setHubSharing(null); void post('/api/hub-share', { ...details, packageID, trainerVersion: CURRENT_VERSION, language }); }} />}
    {trainDialogOpen && <TrainDialog language={language} splits={worker?.splits} outside={unlabelledFrames.length} onLabelRest={labelRest} current={modelSize} epochs={epochs} freshStart={trainFreshStart} onCancel={() => setTrainDialogOpen(false)} onStart={startTraining} />}
    <GpuDialogs api={api} language={language} gpu={worker?.gpu} ready={!!worker?.projectRoot} busy={isWorking} operationName={(operation) => jobTitle(language, operation)} choose={(choice) => post('/api/gpu-choice', { choice }).then(() => refreshStatus.current?.()).catch((error) => setWorker((current) => current ? { ...current, error: String(error) } : current))} />
    <JobDialog api={api} language={language} fallback={worker?.jobs} cancel={(jobId) => post(`/api/jobs/${jobId}/cancel`)} cancelSimulation={(keep) => post('/api/simulation-cancel', { keep })} onJobEnded={() => refreshStatus.current?.()}
      renderResult={(job, close) => <><ExportResult job={job} language={language} onReveal={(exportName) => void post('/api/reveal-training-folder', { exportName }).catch(() => undefined)} onOpenFrame={(frameID) => { setSelectedFrameID(frameID); close(); }} /><ConsistencyResult job={job} language={language} onOpenFrame={(frameID) => { setSelectedFrameID(frameID); close(); }} /></>} />
    {consistencyOpen && <ConsistencyDialog language={language} tier={advanced.tier === 'auto' ? (worker?.hardwareTier?.detected ?? 'weak') : advanced.tier} registry={worker?.modelRegistry ?? []} onClose={() => setConsistencyOpen(false)} onStart={(options) => { setConsistencyOpen(false); void runML('/api/consistency-check', { ...options, tier: advanced.tier }); }} />}
    {exportOpen && <ExportDialog language={language} mlReady={!!worker?.mlReady} accelerated={worker?.hardware?.accelerator.kind === 'apple-gpu' || worker?.hardware?.accelerator.kind === 'cuda'} registry={worker?.modelRegistry ?? []} vlmAllowed={(advanced.tier === 'auto' ? worker?.hardwareTier?.detected : advanced.tier) !== 'weak'} onClose={() => setExportOpen(false)} onStart={(options) => { setExportOpen(false); void runML('/api/export-dataset', options); }} />}
    {onnxForm && <div className="walkthrough-backdrop" role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget) setOnnxForm(null); }}><form className="onnx-dialog" role="dialog" aria-modal="true" aria-labelledby="onnx-title" onSubmit={(event) => { event.preventDefault(); const form = onnxForm; setOnnxForm(null); void runML('/api/import-onnx', form); }}><h2 id="onnx-title">{x.importOnnx}</h2><p>{x.importOnnxHelp}</p><label>{x.onnxName}<input value={onnxForm.name} onChange={(event) => setOnnxForm({ ...onnxForm, name: event.target.value })} /></label><label>{x.onnxClasses}<input required placeholder="player, ball, referee" value={onnxForm.classNames} onChange={(event) => setOnnxForm({ ...onnxForm, classNames: event.target.value })} /><small>{x.onnxClassesHint(categories.join(', '))}</small></label><label>{x.onnxInputSize}<input type="number" min={64} max={4096} step={32} value={onnxForm.inputSize} onChange={(event) => setOnnxForm({ ...onnxForm, inputSize: Number(event.target.value) })} /><small>{x.onnxInputSizeHint}</small></label><label>{x.onnxLicense}<input placeholder="AGPL-3.0" value={onnxForm.license} onChange={(event) => setOnnxForm({ ...onnxForm, license: event.target.value })} /></label><div className="onnx-actions"><button data-hint={h.cancel} type="button" className="secondary-button" onClick={() => setOnnxForm(null)}>{x.cancel}</button><button data-hint={h.chooseOnnx} type="submit" className="primary-button" disabled={!onnxForm.classNames.trim()}>{x.onnxChooseFile}</button></div></form></div>}
    {recoExportOpen && <RecoExportDialog language={language} packages={worker?.modelLibrary?.packages ?? []} categoryName={categoryName} onCancel={() => setRecoExportOpen(false)} onExport={(packageID, classes) => { setRecoExportOpen(false); void runML('/api/export-reco', { packageID, classes }); }} />}
    {whatsNewOpen && <WhatsNew language={language} version={CURRENT_VERSION} onClose={closeWhatsNew} />}
    {fieldOffer && <FieldOfferDialog language={language} onCancel={() => setFieldOffer(null)} onSetField={() => { setFieldOffer(null); setFieldEditorOpen(true); }} onContinue={() => { const start = fieldOffer; setFieldOffer(null); setFieldOfferSkipped(true); start(); }} />}
    {fieldEditorOpen && fieldFrame && <FieldGeometryEditor key={fieldFrame.videoName} language={language} api={api} frame={fieldFrame} existing={fieldFor(fieldFrame.videoName)} videoCount={videoNames.length} onSave={saveFieldGeometry} onRemove={removeFieldGeometry} onCancel={() => setFieldEditorOpen(false)} />}
    {onboardingChoiceOpen && !languagePromptOpen && <div className="walkthrough-backdrop" role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget) finishOnboarding(); }}><section className="onboarding-choice-dialog" role="dialog" aria-modal="true" aria-labelledby="onboarding-choice-title"><button data-hint={h.close} type="button" className="walkthrough-close" aria-label={t.close} onClick={finishOnboarding}>×</button><h2 id="onboarding-choice-title">{t.onboardingChoiceTitle}</h2><p>{t.onboardingChoiceSubtitle}</p><div className="onboarding-choice-options"><button data-hint={h.watchVideo} type="button" onClick={() => { setOnboardingChoiceOpen(false); setVideoWalkthroughOpen(true); }}><strong>▶ {t.onboardingWatchVideo}</strong><span>{t.onboardingWatchVideoHint}</span></button><button data-hint={h.steps} type="button" onClick={() => { setOnboardingChoiceOpen(false); setWalkthroughStep(0); setWalkthroughOpen(true); }}><strong>☰ {t.onboardingSteps}</strong><span>{t.onboardingStepsHint}</span></button></div><small>Videos and images always remain on this computer.</small></section></div>}
    {videoWalkthroughOpen && <div className="walkthrough-backdrop" role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget) finishOnboarding(); }}><section className="video-walkthrough-dialog" role="dialog" aria-modal="true" aria-labelledby="video-walkthrough-title"><div className="video-walkthrough-header"><h2 id="video-walkthrough-title">{t.videoWalkthroughTitle}</h2><button data-hint={h.close} type="button" className="primary-button" onClick={finishOnboarding}>{t.done}</button></div><video src={`/walkthrough-${language}.mp4`} controls autoPlay playsInline /></section></div>}
    {walkthroughOpen && !languagePromptOpen && <div className="walkthrough-backdrop" role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget) finishOnboarding(); }}><section className="walkthrough-dialog" role="dialog" aria-modal="true" aria-labelledby="walkthrough-title"><button data-hint={h.close} type="button" className="walkthrough-close" aria-label={t.close} onClick={finishOnboarding}>×</button><div className="walkthrough-kicker">{t.step} {walkthroughStep + 1} / {t.walkthrough.length}</div><h2 id="walkthrough-title">{t.walkthroughTitle}</h2><div className="walkthrough-progress" aria-hidden="true">{t.walkthrough.map((_, index) => <span key={index} className={index <= walkthroughStep ? 'active' : ''} />)}</div><article><div className="walkthrough-number">{walkthroughStep + 1}</div><div><h3>{t.walkthrough[walkthroughStep][0]}</h3><p>{t.walkthrough[walkthroughStep][1]}</p></div></article><footer><button data-hint={h.back} type="button" className="secondary-button" onClick={() => setWalkthroughStep((value) => Math.max(0, value - 1))} disabled={walkthroughStep === 0}>{t.back}</button><button data-hint={walkthroughStep < t.walkthrough.length - 1 ? h.forward : h.close} type="button" className="primary-button walkthrough-next" onClick={() => { if (walkthroughStep < t.walkthrough.length - 1) setWalkthroughStep((value) => value + 1); else finishOnboarding(); }}><span>{walkthroughStep < t.walkthrough.length - 1 ? t.next : t.done}</span><b className="forward-arrow" aria-hidden="true">{walkthroughStep < t.walkthrough.length - 1 ? '→' : '✓'}</b></button></footer></section></div>}
  </main>;
}
