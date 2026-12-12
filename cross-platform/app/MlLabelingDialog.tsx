import { useEffect, useRef, useState } from 'react';

type Language = 'de' | 'en' | 'es' | 'fr';
type Rect = [number, number, number, number]; // x0, y0, x1, y1 as fractions of the image

export type MlLabelingVideo = { index: number; name: string; duration: number; width: number; height: number };
export type MlLabelingInfo = {
  folder: string; videos: MlLabelingVideo[]; categories: string[]; prompts: Record<string, string[]>;
  backend: 'mlx' | 'torch'; model: string; licenseAccepted: boolean; licenseUrl: string; maxImages: number; projectCreated?: boolean;
  models?: { accurate: string; sam3?: string; fast: string }; thresholds?: Record<string, number>; vlmModels?: string[]; mlReady?: boolean; squadLimits?: Record<string, number>;
};

const MIN_SIZE = 0.03;
const MAX_POINTS = 64;
type Point = [number, number];

/** Every n-th point of a traced stroke, so that at most MAX_POINTS remain. */
function thin(points: Point[]): Point[] {
  if (points.length <= MAX_POINTS) return points;
  const step = points.length / MAX_POINTS;
  return Array.from({ length: MAX_POINTS }, (_, index) => points[Math.floor(index * step)]);
}
const DEFAULT_OFF = new Set(['hoop', 'goal', 'goalpost']);

const TEXT: Record<Language, {
  title: string; intro: string; folder: string; video: string; videos: string; videosHint: string; autoTest: (tests: number, own: boolean) => string; autoTestHint: string; needVideo: string; position: string; positionHint: string;
  regionHint: string; freeHint: string; modeRect: string; modeFree: string; undoPoint: string; redraw: string; needPoints: string; points: (n: number) => string; region: (w: number, h: number) => string; whole: string; wholeHint: string;
  count: string; countHint: string; crop: string; cropHint: string; classes: string; promptHint: string;
  threshold: string; thresholdHint: string; quality: string; qualityAccurate: string; qualitySam3: string; qualityFast: string; qualityHint: string; torchModel: (model: string) => string; hfHint: string; tileAll: string; tileAllHint: string; vlmCheck: string; vlmCheckHint: string; vlmNeedsSetup: string; vlmModel: string; minShort: string; fullField: string; fullFieldHint: string; maxShort: string; backend: (model: string, mlx: boolean) => string;
  license: string; licenseLink: string; licenseHint: string; cancel: string; cancelHint: string; needLicense: string; needClass: string; licenseTitle: string; start: string; startHint: string; loading: string; previewFailed: string;
}> = {
  de: {
    title: 'ML-Labeling mit SAM 3', intro: 'Ziehe im Bild ein Rechteck um den Bereich, der untersucht werden soll. SAM 3 erzeugt darin die gewählte Anzahl Bilder samt Boxen; sie landen zur Prüfung in der Warteschlange.',
    folder: 'Ordner', video: 'Video', videos: 'Videos für dieses Labeling', videosHint: 'Die Bilder werden nach Länge auf die angekreuzten Videos verteilt. Der Bereich gilt für alle (feste Kamera).', autoTest: (n, own) => own ? `+ ${n} unabhängige Testbilder aus dem letzten angekreuzten Video` : `+ ${n} unabhängige Testbilder aus den letzten 15 % des Videos`, autoTestHint: 'Testbilder werden nie trainiert und dienen dem Modellvergleich. Etwa ein Fünftel der Trainingsbilder, mindestens 10.', needVideo: 'Mindestens ein Video ankreuzen.', position: 'Vorschau-Position', positionHint: 'Welches Bild des Videos als Vorschau gezeigt wird. Der Bereich gilt für alle Bilder.',
    regionHint: 'Rechteck aufziehen = Bereich wählen. Neu aufziehen ersetzt ihn.', freeHint: 'Freie Form: mit gedrückter Maus um den Bereich fahren oder Punkt für Punkt klicken (mindestens 3).', modeRect: 'Rechteck', modeFree: 'Freie Form', undoPoint: 'Letzten Punkt entfernen', redraw: 'Neu zeichnen', needPoints: 'Mindestens 3 Punkte setzen oder den Bereich umfahren.', points: (n) => `${n} Punkte`, region: (w, h) => `Bereich: ${w} × ${h} px`, whole: 'Ganzes Bild', wholeHint: 'Setzt den Bereich auf das ganze Bild zurück.',
    count: 'Anzahl Bilder', countHint: 'So viele Bilder werden gleichmäßig über das ganze Video verteilt entnommen.',
    crop: 'Bilder auf den Bereich zuschneiden', cropHint: 'An: gespeichert wird nur der Ausschnitt (größere Objekte, eigene Kameraansicht). Aus: das ganze Bild wird gespeichert, markiert wird nur im Bereich.',
    classes: 'Klassen und Suchbegriffe (englisch, mit Komma getrennt)', promptHint: 'Kurze englische Begriffe funktionieren am besten, z. B. „basketball“ oder „referee“.',
    quality: 'Modell', qualityAccurate: 'Genau: SAM 3.1 (voll)', qualitySam3: 'Genau: SAM 3 (voll, zum Vergleich)', qualityFast: 'Schnell (klein)', torchModel: (model) => `SAM 3 (${model}, PyTorch) – SAM 3.1 gibt es hier nur auf Apple silicon`, hfHint: 'Die SAM-3-Gewichte sind bei Meta freigabepflichtig: vorher auf huggingface.co/facebook/sam3 Zugang beantragen und einmal „hf auth login“ im Terminal ausführen.', qualityHint: 'Genau nutzt das größte Modell in voller Genauigkeit (einmalig etwa 3,5 GB), Schnell ein stark verkleinertes (0,7 GB).', tileAll: 'Große Bereiche in Kacheln durchsuchen', tileAllHint: 'Sucht zusätzlich in überlappenden Ausschnitten – langsamer, findet aber kleine, weit entfernte Spieler. Der Ball wird immer in Kacheln gesucht.', vlmCheck: 'Zweitprüfung mit Qwen (VLM)', vlmCheckHint: 'Ein lokales Sprach-Bild-Modell prüft jede Box: Spieler, Torwart oder Schiedsrichter wird bestätigt oder korrigiert, Zuschauer und falsche Bälle werden entfernt. Lädt einmalig das Modell (Qwen4 35B: 37 GB, Qwen3.6 35B: 23 GB, 9B: 6,6 GB, 4B: 3,4 GB).', vlmNeedsSetup: 'Für die Zweitprüfung zuerst „ML einrichten“.', vlmModel: 'VLM', fullField: '🏟 Ganzes Spielfeld im Blick – Kaderlimit', fullFieldHint: 'Ist das ganze Feld im Bild, kann es nie mehr Spieler, Schiris, Bälle oder Körbe geben, als die Sportart erlaubt (Basketball: 10 Spieler, 2 Schiris, 1 Ball, 2 Körbe). Darüber hinaus bleiben nur die sichersten Boxen; solche Bilder werden zur Prüfung markiert. In Pausen (mehrere Bälle) ausschalten.', maxShort: 'max.', minShort: 'min.', threshold: 'Mindest-Sicherheit', thresholdHint: 'Niedriger findet mehr, aber auch mehr Fehltreffer. 0,30 ist ein guter Start.',
    backend: (model, mlx) => `Läuft lokal mit ${model} (${mlx ? 'MLX auf Apple silicon' : 'PyTorch'}). Beim ersten Start wird SAM 3 einmalig in eine eigene Umgebung installiert.`,
    license: 'Ich stimme der SAM License von Meta für die SAM-3-Gewichte zu.', licenseLink: 'Lizenz lesen', licenseHint: 'SAM 3 ist nicht Teil von Reco Trainer. Die Gewichte werden erst nach deiner Zustimmung geladen.',
    needLicense: 'Zum Starten oben der SAM License zustimmen.', needClass: 'Mindestens eine Klasse auswählen.', licenseTitle: 'Lizenz für SAM 3 (einmalig)', cancel: 'Abbrechen', cancelHint: 'Schließt das Fenster, ohne zu starten.', start: 'Bilder erzeugen und markieren', startHint: 'Startet Extraktion und SAM-3-Markierung. Abbrechen ist jederzeit möglich, fertige Bilder bleiben.', loading: 'Lade Vorschau …', previewFailed: 'Vorschau konnte nicht geladen werden.',
  },
  en: {
    title: 'ML labeling with SAM 3', intro: 'Drag a rectangle around the area to examine. SAM 3 creates the chosen number of images in it, with boxes; they go to the review queue.',
    folder: 'Folder', video: 'Video', videos: 'Videos for this labeling', videosHint: 'The images are spread over the ticked videos by length. The area applies to all of them (fixed camera).', autoTest: (n, own) => own ? `+ ${n} independent test images from the last ticked video` : `+ ${n} independent test images from the last 15 % of the video`, autoTestHint: 'Test images are never trained on and are used to compare models. About a fifth of the training images, at least 10.', needVideo: 'Tick at least one video.', position: 'Preview position', positionHint: 'Which image of the video is shown as preview. The area applies to all images.',
    regionHint: 'Drag a rectangle to choose the area. Dragging again replaces it.', freeHint: 'Free form: hold the mouse and trace around the area, or click point by point (at least 3).', modeRect: 'Rectangle', modeFree: 'Free form', undoPoint: 'Remove last point', redraw: 'Draw again', needPoints: 'Set at least 3 points or trace the area.', points: (n) => `${n} points`, region: (w, h) => `Area: ${w} × ${h} px`, whole: 'Whole image', wholeHint: 'Resets the area to the whole image.',
    count: 'Number of images', countHint: 'This many images are taken, evenly spread over the whole video.',
    crop: 'Crop images to the area', cropHint: 'On: only the cut-out is stored (larger objects, its own camera view). Off: the whole image is stored, only the area is labelled.',
    classes: 'Classes and search terms (English, comma separated)', promptHint: 'Short English terms work best, e.g. “basketball” or “referee”.',
    quality: 'Model', qualityAccurate: 'Accurate: SAM 3.1 (full)', qualitySam3: 'Accurate: SAM 3 (full, to compare)', qualityFast: 'Fast (small)', torchModel: (model) => `SAM 3 (${model}, PyTorch) – SAM 3.1 is only available on Apple silicon here`, hfHint: 'The SAM 3 weights are gated by Meta: request access at huggingface.co/facebook/sam3 beforehand and run “hf auth login” once in a terminal.', qualityHint: 'Accurate uses the largest model at full precision (about 3.5 GB once), Fast a strongly reduced one (0.7 GB).', tileAll: 'Search large areas in tiles', tileAllHint: 'Also searches overlapping cut-outs – slower, but finds small, distant players. The ball is always searched in tiles.', vlmCheck: 'Second check with Qwen (VLM)', vlmCheckHint: 'A local vision-language model checks every box: player, goalkeeper or referee is confirmed or corrected, spectators and wrong balls are removed. Downloads the model once (Qwen4 35B: 37 GB, Qwen3.6 35B: 23 GB, 9B: 6.6 GB, 4B: 3.4 GB).', vlmNeedsSetup: 'For the second check, run “Set up ML” first.', vlmModel: 'VLM', fullField: '🏟 Whole pitch in view – squad limit', fullFieldHint: 'With the whole field in the picture there can never be more players, referees, balls or hoops than the sport allows (basketball: 10 players, 2 referees, 1 ball, 2 hoops). Above that only the most confident boxes are kept, and such images are flagged for review. Switch it off for breaks (several balls).', maxShort: 'max.', minShort: 'min.', threshold: 'Minimum confidence', thresholdHint: 'Lower finds more, but also more false hits. 0.30 is a good start.',
    backend: (model, mlx) => `Runs locally with ${model} (${mlx ? 'MLX on Apple silicon' : 'PyTorch'}). On first use SAM 3 is installed once into its own environment.`,
    license: 'I agree to Meta’s SAM License for the SAM 3 weights.', licenseLink: 'Read the license', licenseHint: 'SAM 3 is not part of Reco Trainer. The weights are only downloaded after you agree.',
    needLicense: 'To start, agree to the SAM License above.', needClass: 'Select at least one class.', licenseTitle: 'SAM 3 license (once)', cancel: 'Cancel', cancelHint: 'Closes the window without starting.', start: 'Create and label images', startHint: 'Starts extraction and SAM 3 labeling. You can cancel at any time; finished images are kept.', loading: 'Loading preview …', previewFailed: 'The preview could not be loaded.',
  },
  es: {
    title: 'Etiquetado ML con SAM 3', intro: 'Dibuja un rectángulo alrededor de la zona a examinar. SAM 3 crea en ella el número de imágenes elegido, con cajas; van a la cola de revisión.',
    folder: 'Carpeta', video: 'Vídeo', videos: 'Vídeos para este etiquetado', videosHint: 'Las imágenes se reparten entre los vídeos marcados según su duración. La zona vale para todos (cámara fija).', autoTest: (n, own) => own ? `+ ${n} imágenes de prueba independientes del último vídeo marcado` : `+ ${n} imágenes de prueba independientes del último 15 % del vídeo`, autoTestHint: 'Las imágenes de prueba nunca se entrenan y sirven para comparar modelos. Aproximadamente un quinto de las de entrenamiento, al menos 10.', needVideo: 'Marca al menos un vídeo.', position: 'Posición de la vista previa', positionHint: 'Qué imagen del vídeo se muestra como vista previa. La zona vale para todas las imágenes.',
    regionHint: 'Arrastra un rectángulo para elegir la zona. Volver a arrastrar la sustituye.', freeHint: 'Forma libre: mantén pulsado el ratón y rodea la zona, o haz clic punto a punto (al menos 3).', modeRect: 'Rectángulo', modeFree: 'Forma libre', undoPoint: 'Quitar el último punto', redraw: 'Dibujar de nuevo', needPoints: 'Marca al menos 3 puntos o rodea la zona.', points: (n) => `${n} puntos`, region: (w, h) => `Zona: ${w} × ${h} px`, whole: 'Imagen completa', wholeHint: 'Restablece la zona a la imagen completa.',
    count: 'Número de imágenes', countHint: 'Se toman tantas imágenes, repartidas por todo el vídeo.',
    crop: 'Recortar las imágenes a la zona', cropHint: 'Sí: solo se guarda el recorte (objetos más grandes, vista de cámara propia). No: se guarda la imagen completa y solo se etiqueta la zona.',
    classes: 'Clases y términos de búsqueda (en inglés, separados por comas)', promptHint: 'Funcionan mejor términos cortos en inglés, p. ej. «basketball» o «referee».',
    quality: 'Modelo', qualityAccurate: 'Preciso: SAM 3.1 (completo)', qualitySam3: 'Preciso: SAM 3 (completo, para comparar)', qualityFast: 'Rápido (pequeño)', torchModel: (model) => `SAM 3 (${model}, PyTorch) – SAM 3.1 aquí solo está disponible en Apple silicon`, hfHint: 'Los pesos de SAM 3 requieren aprobación de Meta: solicita acceso en huggingface.co/facebook/sam3 antes y ejecuta una vez «hf auth login» en una terminal.', qualityHint: 'Preciso usa el modelo más grande con precisión completa (unos 3,5 GB una vez), Rápido uno muy reducido (0,7 GB).', tileAll: 'Buscar zonas grandes por mosaicos', tileAllHint: 'Busca además en recortes solapados: más lento, pero encuentra jugadores pequeños y lejanos. El balón siempre se busca por mosaicos.', vlmCheck: 'Segunda revisión con Qwen (VLM)', vlmCheckHint: 'Un modelo local de visión y lenguaje revisa cada caja: confirma o corrige jugador, portero o árbitro y quita espectadores y balones falsos. Descarga el modelo una vez (Qwen4 35B: 37 GB, Qwen3.6 35B: 23 GB, 9B: 6,6 GB, 4B: 3,4 GB).', vlmNeedsSetup: 'Para la segunda revisión, primero «Configurar ML».', vlmModel: 'VLM', fullField: '🏟 Todo el campo a la vista – límite de plantilla', fullFieldHint: 'Con todo el campo en la imagen nunca puede haber más jugadores, árbitros, balones o canastas de los que permite el deporte (baloncesto: 10 jugadores, 2 árbitros, 1 balón, 2 canastas). Por encima se conservan solo las cajas más seguras y esas imágenes se marcan para revisar. Desactívalo en las pausas (varios balones).', maxShort: 'máx.', minShort: 'mín.', threshold: 'Confianza mínima', thresholdHint: 'Más bajo encuentra más, pero también más errores. 0,30 es un buen comienzo.',
    backend: (model, mlx) => `Se ejecuta localmente con ${model} (${mlx ? 'MLX en Apple silicon' : 'PyTorch'}). La primera vez SAM 3 se instala una vez en su propio entorno.`,
    license: 'Acepto la SAM License de Meta para los pesos de SAM 3.', licenseLink: 'Leer la licencia', licenseHint: 'SAM 3 no forma parte de Reco Trainer. Los pesos solo se descargan tras tu aceptación.',
    needLicense: 'Para empezar, acepta arriba la SAM License.', needClass: 'Selecciona al menos una clase.', licenseTitle: 'Licencia de SAM 3 (una vez)', cancel: 'Cancelar', cancelHint: 'Cierra la ventana sin iniciar.', start: 'Crear y etiquetar imágenes', startHint: 'Inicia la extracción y el etiquetado con SAM 3. Puedes cancelar en cualquier momento; las imágenes terminadas se conservan.', loading: 'Cargando vista previa …', previewFailed: 'No se pudo cargar la vista previa.',
  },
  fr: {
    title: 'Annotation ML avec SAM 3', intro: 'Tracez un rectangle autour de la zone à examiner. SAM 3 y crée le nombre d’images choisi, avec des boîtes ; elles vont dans la file de vérification.',
    folder: 'Dossier', video: 'Vidéo', videos: 'Vidéos pour cette annotation', videosHint: 'Les images sont réparties sur les vidéos cochées selon leur durée. La zone vaut pour toutes (caméra fixe).', autoTest: (n, own) => own ? `+ ${n} images de test indépendantes de la dernière vidéo cochée` : `+ ${n} images de test indépendantes des derniers 15 % de la vidéo`, autoTestHint: 'Les images de test ne sont jamais entraînées et servent à comparer les modèles. Environ un cinquième des images d’entraînement, au moins 10.', needVideo: 'Cochez au moins une vidéo.', position: 'Position de l’aperçu', positionHint: 'Quelle image de la vidéo sert d’aperçu. La zone vaut pour toutes les images.',
    regionHint: 'Tracez un rectangle pour choisir la zone. Le retracer la remplace.', freeHint: 'Forme libre : maintenez la souris et entourez la zone, ou cliquez point par point (au moins 3).', modeRect: 'Rectangle', modeFree: 'Forme libre', undoPoint: 'Retirer le dernier point', redraw: 'Redessiner', needPoints: 'Placez au moins 3 points ou entourez la zone.', points: (n) => `${n} points`, region: (w, h) => `Zone : ${w} × ${h} px`, whole: 'Image entière', wholeHint: 'Remet la zone sur l’image entière.',
    count: 'Nombre d’images', countHint: 'Autant d’images sont prises, réparties sur toute la vidéo.',
    crop: 'Recadrer les images sur la zone', cropHint: 'Activé : seul le recadrage est enregistré (objets plus grands, vue de caméra propre). Désactivé : l’image entière est enregistrée, seule la zone est annotée.',
    classes: 'Classes et termes de recherche (en anglais, séparés par des virgules)', promptHint: 'Des termes anglais courts fonctionnent le mieux, p. ex. « basketball » ou « referee ».',
    quality: 'Modèle', qualityAccurate: 'Précis : SAM 3.1 (complet)', qualitySam3: 'Précis : SAM 3 (complet, pour comparer)', qualityFast: 'Rapide (petit)', torchModel: (model) => `SAM 3 (${model}, PyTorch) – SAM 3.1 n’est disponible ici que sur Apple silicon`, hfHint: 'Les poids SAM 3 sont soumis à l’accord de Meta : demandez l’accès sur huggingface.co/facebook/sam3 au préalable et exécutez une fois « hf auth login » dans un terminal.', qualityHint: 'Précis utilise le plus grand modèle en pleine précision (environ 3,5 Go une fois), Rapide un modèle très réduit (0,7 Go).', tileAll: 'Chercher les grandes zones par tuiles', tileAllHint: 'Cherche aussi dans des découpes qui se chevauchent : plus lent, mais trouve les joueurs petits et lointains. Le ballon est toujours cherché par tuiles.', vlmCheck: 'Seconde vérification avec Qwen (VLM)', vlmCheckHint: 'Un modèle vision-langage local vérifie chaque boîte : joueur, gardien ou arbitre est confirmé ou corrigé, spectateurs et faux ballons sont retirés. Télécharge le modèle une fois (Qwen4 35B : 37 Go, Qwen3.6 35B : 23 Go, 9B : 6,6 Go, 4B : 3,4 Go).', vlmNeedsSetup: 'Pour la seconde vérification, d’abord « Configurer le ML ».', vlmModel: 'VLM', fullField: '🏟 Tout le terrain en vue – limite d’effectif', fullFieldHint: 'Avec tout le terrain dans l’image, il ne peut jamais y avoir plus de joueurs, d’arbitres, de ballons ou de paniers que le sport ne le permet (basket : 10 joueurs, 2 arbitres, 1 ballon, 2 paniers). Au-delà, seules les boîtes les plus sûres sont gardées et ces images sont signalées. À désactiver pendant les pauses (plusieurs ballons).', maxShort: 'max.', minShort: 'min.', threshold: 'Confiance minimale', thresholdHint: 'Plus bas trouve plus, mais aussi plus d’erreurs. 0,30 est un bon départ.',
    backend: (model, mlx) => `Fonctionne localement avec ${model} (${mlx ? 'MLX sur Apple silicon' : 'PyTorch'}). À la première utilisation, SAM 3 est installé une fois dans son propre environnement.`,
    license: 'J’accepte la SAM License de Meta pour les poids SAM 3.', licenseLink: 'Lire la licence', licenseHint: 'SAM 3 ne fait pas partie de Reco Trainer. Les poids ne sont téléchargés qu’après votre accord.',
    needLicense: 'Pour lancer, acceptez la SAM License ci-dessus.', needClass: 'Sélectionnez au moins une classe.', licenseTitle: 'Licence SAM 3 (une fois)', cancel: 'Annuler', cancelHint: 'Ferme la fenêtre sans démarrer.', start: 'Créer et annoter les images', startHint: 'Lance l’extraction et l’annotation SAM 3. Annulation possible à tout moment ; les images terminées sont conservées.', loading: 'Chargement de l’aperçu …', previewFailed: 'L’aperçu n’a pas pu être chargé.',
  },
};

export const mlLabelingText = TEXT;

/** The side-panel entry that opens the dialog. */
export const mlLabelingSection: Record<Language, { title: string; button: string; detail: string; hint: string; quickStart: string }> = {
  de: { title: 'ML-Labeling (SAM 3)', button: 'Video wählen …', detail: 'Bereich im Bild wählen, Anzahl festlegen – SAM 3 erzeugt Bilder samt Boxen zur Prüfung.', hint: 'Fragt nach einem Ordner mit einem Video. Danach Bereich, Anzahl und Klassen wählen.', quickStart: 'Direkt loslegen: Arbeitsordner mit Videos wählen – das Projekt wird angelegt, SAM 3 erzeugt Trainings- und Testbilder samt Boxen.' },
  en: { title: 'ML labeling (SAM 3)', button: 'Choose video …', detail: 'Pick an area of the image and a number – SAM 3 creates images with boxes for review.', hint: 'Asks for a folder with a video. Then choose the area, number and classes.', quickStart: 'Start right away: choose a working folder with videos – the project is created, SAM 3 makes training and test images with boxes.' },
  es: { title: 'Etiquetado ML (SAM 3)', button: 'Elegir vídeo …', detail: 'Elige una zona de la imagen y un número: SAM 3 crea imágenes con cajas para revisar.', hint: 'Pide una carpeta con un vídeo. Después elige zona, número y clases.', quickStart: 'Empieza ya: elige una carpeta de trabajo con vídeos; se crea el proyecto y SAM 3 genera imágenes de entrenamiento y de prueba con cajas.' },
  fr: { title: 'Annotation ML (SAM 3)', button: 'Choisir une vidéo …', detail: 'Choisissez une zone de l’image et un nombre : SAM 3 crée des images avec boîtes à vérifier.', hint: 'Demande un dossier avec une vidéo. Choisissez ensuite la zone, le nombre et les classes.', quickStart: 'Commencez tout de suite : choisissez un dossier de travail avec des vidéos ; le projet est créé et SAM 3 produit des images d’entraînement et de test avec boîtes.' },
};

/** Choose video, area, number of images and classes, then start the "ml-labeling" job. */
export default function MlLabelingDialog({ language, api, info, onCancel, onStart }: {
  language: Language; api: string; info: MlLabelingInfo; onCancel: () => void;
  onStart: (payload: Record<string, unknown>) => Promise<void>;
}) {
  const t = TEXT[language];
  const [videoIndex, setVideoIndex] = useState(0);
  const [chosenVideos, setChosenVideos] = useState<number[]>(() => info.videos.map((item) => item.index));
  const [autoTest, setAutoTest] = useState(true);
  const [position, setPosition] = useState(0.5);
  const [rect, setRect] = useState<Rect>([0, 0, 1, 1]);
  const [mode, setMode] = useState<'rect' | 'free'>('free');
  const [polygon, setPolygon] = useState<Point[]>([]);
  const [stroke, setStroke] = useState<Point[] | null>(null);
  const [draft, setDraft] = useState<Rect | null>(null);
  const [count, setCount] = useState(Math.min(30, info.maxImages));
  const [crop, setCrop] = useState(true);
  const [fullField, setFullField] = useState(true);
  const [limits, setLimits] = useState<Record<string, number>>(() => ({ ...(info.squadLimits ?? {}) }));
  const [quality, setQuality] = useState<'accurate' | 'sam3' | 'fast'>('accurate');
  const [tileAll, setTileAll] = useState(true);
  const [thresholds, setThresholds] = useState<Record<string, number>>(() => Object.fromEntries(info.categories.map((name) => [name, info.thresholds?.[name] ?? (name === 'ball' || name === 'puck' ? 0.25 : 0.35)])));
  const [vlmCheck, setVlmCheck] = useState(Boolean(info.mlReady));
  const [vlmModel, setVlmModel] = useState(info.vlmModels?.[0] ?? 'qwen4-35b-a3b-vlm');
  const [selected, setSelected] = useState<string[]>(() => info.categories.filter((name) => !DEFAULT_OFF.has(name)));
  const [prompts, setPrompts] = useState<Record<string, string>>(() => Object.fromEntries(info.categories.map((name) => [name, (info.prompts[name] ?? [name]).join(', ')])));
  const [licenseAccepted, setLicenseAccepted] = useState(info.licenseAccepted);
  const [imageState, setImageState] = useState<'loading' | 'ready' | 'failed'>('loading');
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const imageRef = useRef<HTMLImageElement | null>(null);
  const video = info.videos[videoIndex] ?? info.videos[0];

  useEffect(() => { setImageState('loading'); }, [videoIndex, position]);

  function fractionFrom(event: { clientX: number; clientY: number }): [number, number] | null {
    const box = imageRef.current?.getBoundingClientRect();
    if (!box || box.width <= 0 || box.height <= 0) return null;
    const clamp = (value: number) => Math.min(1, Math.max(0, value));
    return [clamp((event.clientX - box.left) / box.width), clamp((event.clientY - box.top) / box.height)];
  }
  function startDraw(event: React.PointerEvent<HTMLDivElement>) {
    const point = fractionFrom(event);
    if (!point) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    if (mode === 'free') setStroke([point]);
    else setDraft([point[0], point[1], point[0], point[1]]);
  }
  function moveDraw(event: React.PointerEvent<HTMLDivElement>) {
    const point = fractionFrom(event);
    if (!point) return;
    if (mode === 'free') {
      setStroke((current) => {
        if (!current) return current;
        const last = current[current.length - 1];
        return Math.hypot(point[0] - last[0], point[1] - last[1]) >= 0.006 ? [...current, point] : current;
      });
    } else if (draft) setDraft([draft[0], draft[1], point[0], point[1]]);
  }
  function endDraw() {
    if (mode === 'free') {
      if (stroke) {
        const xs = stroke.map((item) => item[0]);
        const ys = stroke.map((item) => item[1]);
        const traced = stroke.length >= 8 && Math.max(...xs) - Math.min(...xs) >= MIN_SIZE && Math.max(...ys) - Math.min(...ys) >= MIN_SIZE;
        if (traced) setPolygon(thin(stroke));
        else setPolygon((current) => current.length < MAX_POINTS ? [...current, stroke[0]] : current);
      }
      setStroke(null);
      return;
    }
    if (draft && Math.abs(draft[2] - draft[0]) >= MIN_SIZE && Math.abs(draft[3] - draft[1]) >= MIN_SIZE) {
      setRect([Math.min(draft[0], draft[2]), Math.min(draft[1], draft[3]), Math.max(draft[0], draft[2]), Math.max(draft[1], draft[3])]);
    }
    setDraft(null);
  }
  function resetArea() { setRect([0, 0, 1, 1]); setPolygon([]); }

  const shown: Rect = draft ? [Math.min(draft[0], draft[2]), Math.min(draft[1], draft[3]), Math.max(draft[0], draft[2]), Math.max(draft[1], draft[3])] : rect;
  const freeReady = polygon.length >= 3;
  const bounds: Rect = mode === 'free' && freeReady ? [Math.min(...polygon.map((p) => p[0])), Math.min(...polygon.map((p) => p[1])), Math.max(...polygon.map((p) => p[0])), Math.max(...polygon.map((p) => p[1]))] : rect;
  const pixels = { x: Math.round(bounds[0] * video.width), y: Math.round(bounds[1] * video.height), width: Math.round((bounds[2] - bounds[0]) * video.width), height: Math.round((bounds[3] - bounds[1]) * video.height) };
  const polygonPixels = mode === 'free' && freeReady ? polygon.map(([x, y]) => [Math.round(x * video.width), Math.round(y * video.height)]) : null;
  const testCount = Math.max(10, Math.min(150, Math.round(count * 0.2)));
  const ownTestVideo = chosenVideos.length >= 2;
  const canStart = !starting && selected.length > 0 && licenseAccepted && count >= 1 && chosenVideos.length > 0 && (mode === 'rect' || freeReady);

  async function start() {
    if (!canStart) return;
    setStarting(true);
    setError(null);
    try {
      await onStart({
        video: video.index, videos: info.videos.map((item) => item.index).filter((index) => chosenVideos.includes(index)), autoTest, region: pixels, polygon: polygonPixels, count, crop, quality, tileAll, thresholds, fullField, limits: fullField ? Object.fromEntries(selected.filter((name) => limits[name]).map((name) => [name, limits[name]])) : {}, vlmCheck: vlmCheck && Boolean(info.mlReady), vlmModel, licenseAccepted,
        categories: selected,
        prompts: Object.fromEntries(selected.map((name) => [name, (prompts[name] ?? '').split(',').map((part) => part.trim()).filter(Boolean)])),
      });
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : String(failure));
      setStarting(false);
    }
  }

  return <div className="walkthrough-backdrop" role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget) onCancel(); }}>
    <section className="field-editor-dialog ml-labeling-dialog" role="dialog" aria-modal="true" aria-labelledby="ml-labeling-title">
      <h2 id="ml-labeling-title">{t.title}</h2>
      <p className="field-editor-intro">{t.intro}</p>
      <p className="field-editor-video">📁 {t.folder}: {info.folder}</p>
      {!info.licenseAccepted && <div className={`ml-labeling-license${licenseAccepted ? ' accepted' : ''}`}>
        <strong>{t.licenseTitle}</strong>
        <label data-hint={t.licenseHint}><input type="checkbox" checked={licenseAccepted} onChange={(event) => setLicenseAccepted(event.target.checked)} /> {t.license}</label>
        <small>{t.licenseHint} <a href={info.licenseUrl} target="_blank" rel="noreferrer">{t.licenseLink}</a></small>
      </div>}
      <div className="field-editor-controls">
        {info.videos.length > 1 && <label className="ml-labeling-field">{t.video}<select value={videoIndex} onChange={(event) => { setVideoIndex(Number(event.target.value)); resetArea(); }}>{info.videos.map((item) => <option key={item.index} value={item.index}>{item.name}</option>)}</select></label>}
        {info.videos.length === 1 && <span className="field-editor-status">🎥 {video.name}</span>}
        <label className="ml-labeling-field" data-hint={t.positionHint}>{t.position}<input type="range" min="0" max="0.95" step="0.05" value={position} onChange={(event) => setPosition(Number(event.target.value))} /></label>
        <span className="field-editor-status done">{t.region(pixels.width, pixels.height)}{mode === 'free' && polygon.length > 0 ? ` · ${t.points(polygon.length)}` : ''}</span>
      </div>
      <div className="field-editor-controls">
        <div className="segmented" role="group">
          <button data-hint={t.freeHint} type="button" className={mode === 'free' ? 'active' : ''} onClick={() => setMode('free')}>{t.modeFree}</button>
          <button data-hint={t.regionHint} type="button" className={mode === 'rect' ? 'active' : ''} onClick={() => setMode('rect')}>{t.modeRect}</button>
        </div>
        {mode === 'free' && <button data-hint={t.undoPoint} type="button" className="secondary-button" onClick={() => setPolygon((current) => current.slice(0, -1))} disabled={!polygon.length}>{t.undoPoint}</button>}
        {mode === 'free' && <button data-hint={t.redraw} type="button" className="secondary-button" onClick={() => setPolygon([])} disabled={!polygon.length}>{t.redraw}</button>}
        {mode === 'rect' && <button data-hint={t.wholeHint} type="button" className="secondary-button" onClick={() => setRect([0, 0, 1, 1])}>{t.whole}</button>}
      </div>
      <p className="field-editor-hint">{mode === 'free' ? t.freeHint : t.regionHint}</p>
      <div className="field-editor-stage">
        {imageState === 'failed' ? <div className="field-editor-missing">{t.previewFailed}</div> : <div className="field-editor-image-wrap hiding" onPointerDown={startDraw} onPointerMove={moveDraw} onPointerUp={endDraw} onPointerCancel={() => setDraft(null)}>
          <img ref={imageRef} src={`${api}/api/ml-labeling/preview?video=${video.index}&at=${position.toFixed(2)}`} alt="" draggable={false} onLoad={() => setImageState('ready')} onError={() => setImageState('failed')} />
          <svg viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true">
            {mode === 'rect' && <path className="field-editor-outside" fillRule="evenodd" d={`M0,0H1V1H0Z M${shown[0]},${shown[1]}H${shown[2]}V${shown[3]}H${shown[0]}Z`} />}
            {mode === 'rect' && <rect className="field-editor-shape closed" x={shown[0]} y={shown[1]} width={shown[2] - shown[0]} height={shown[3] - shown[1]} vectorEffect="non-scaling-stroke" />}
            {mode === 'free' && !stroke && freeReady && <path className="field-editor-outside" fillRule="evenodd" d={`M0,0H1V1H0Z M${polygon.map(([x, y]) => `${x},${y}`).join(' L')}Z`} />}
            {mode === 'free' && !stroke && polygon.length >= 2 && (freeReady
              ? <polygon className="field-editor-shape closed" points={polygon.map(([x, y]) => `${x},${y}`).join(' ')} vectorEffect="non-scaling-stroke" />
              : <polyline className="field-editor-shape" points={polygon.map(([x, y]) => `${x},${y}`).join(' ')} vectorEffect="non-scaling-stroke" />)}
            {mode === 'free' && stroke && stroke.length >= 2 && <polyline className="field-editor-shape" points={stroke.map(([x, y]) => `${x},${y}`).join(' ')} vectorEffect="non-scaling-stroke" />}
          </svg>
          {mode === 'free' && !stroke && polygon.length < 3 && polygon.map(([x, y], index) => <span key={index} className="field-editor-dot" style={{ left: `${x * 100}%`, top: `${y * 100}%` }}><b>{index + 1}</b></span>)}
          {imageState === 'loading' && <span className="ml-labeling-loading">{t.loading}</span>}
        </div>}
      </div>
      <div className="ml-labeling-grid">
        <label className="ml-labeling-field" data-hint={t.countHint}>{t.count}<input type="number" min="1" max={info.maxImages} step="5" value={count} onChange={(event) => setCount(Math.max(1, Math.min(info.maxImages, Math.round(Number(event.target.value) || 1))))} /></label>
        {info.backend === 'mlx' ? <label className="ml-labeling-field" data-hint={t.qualityHint}>{t.quality}<select value={quality} onChange={(event) => setQuality(event.target.value as 'accurate' | 'sam3' | 'fast')}><option value="accurate">{t.qualityAccurate}</option>{info.models?.sam3 && info.models.sam3 !== info.models.accurate && <option value="sam3">{t.qualitySam3}</option>}<option value="fast">{t.qualityFast}</option></select></label> : <span className="field-editor-status" data-hint={t.hfHint}>{t.torchModel(info.model)}</span>}
        <label className="cuda-toggle" data-hint={t.tileAllHint}><input type="checkbox" checked={tileAll} onChange={(event) => setTileAll(event.target.checked)} />{t.tileAll}</label>
        <label className="cuda-toggle" data-hint={info.mlReady ? t.vlmCheckHint : t.vlmNeedsSetup}><input type="checkbox" checked={vlmCheck && Boolean(info.mlReady)} disabled={!info.mlReady} onChange={(event) => setVlmCheck(event.target.checked)} />{t.vlmCheck}</label>
        {vlmCheck && info.mlReady && <label className="ml-labeling-field">{t.vlmModel}<select value={vlmModel} onChange={(event) => setVlmModel(event.target.value)}>{(info.vlmModels ?? ['qwen4-35b-a3b-vlm']).map((name) => <option key={name} value={name}>{name.replace('-vlm', '').replace('qwen', 'Qwen')}</option>)}</select></label>}
        <label className="cuda-toggle" data-hint={t.cropHint}><input type="checkbox" checked={crop} onChange={(event) => setCrop(event.target.checked)} />{t.crop}</label>
      </div>
      {info.videos.length > 1 && <fieldset className="ml-labeling-classes" data-hint={t.videosHint}>
        <legend>{t.videos}</legend>
        <div className="ml-labeling-videos">{info.videos.map((item) => <label key={item.index} className="cuda-toggle"><input type="checkbox" checked={chosenVideos.includes(item.index)} onChange={(event) => setChosenVideos((current) => event.target.checked ? [...current, item.index] : current.filter((index) => index !== item.index))} />{item.name} <small>({Math.max(1, Math.round(item.duration / 60))} min)</small></label>)}</div>
      </fieldset>}
      <label className="cuda-toggle ml-labeling-autotest" data-hint={t.fullFieldHint}><input type="checkbox" checked={fullField} onChange={(event) => setFullField(event.target.checked)} />{t.fullField}</label>
      <label className="cuda-toggle ml-labeling-autotest" data-hint={t.autoTestHint}><input type="checkbox" checked={autoTest} onChange={(event) => setAutoTest(event.target.checked)} />{t.autoTest(testCount, ownTestVideo)}</label>
      <fieldset className="ml-labeling-classes" data-hint={t.promptHint}>
        <legend>{t.classes} · {t.threshold}</legend>
        {info.categories.map((name) => <div key={name} className="ml-labeling-class">
          <label className="cuda-toggle"><input type="checkbox" checked={selected.includes(name)} onChange={(event) => setSelected((current) => event.target.checked ? [...current, name] : current.filter((item) => item !== name))} />{name}</label>
          <input type="text" value={prompts[name] ?? ''} disabled={!selected.includes(name)} onChange={(event) => setPrompts((current) => ({ ...current, [name]: event.target.value }))} />
          {fullField && <label className="ml-labeling-threshold" data-hint={t.fullFieldHint}>{t.maxShort}<input type="number" min="1" max="99" step="1" value={limits[name] ?? ''} placeholder="–" disabled={!selected.includes(name)} onChange={(event) => setLimits((current) => { const value = Math.round(Number(event.target.value)); const next = { ...current }; if (value > 0) next[name] = Math.min(99, value); else delete next[name]; return next; })} /></label>}
          <label className="ml-labeling-threshold" data-hint={t.thresholdHint}>{t.minShort}<input type="number" min="0.05" max="0.95" step="0.05" value={thresholds[name] ?? 0.35} disabled={!selected.includes(name)} onChange={(event) => setThresholds((current) => ({ ...current, [name]: Math.min(0.95, Math.max(0.05, Number(event.target.value) || 0.35)) }))} /></label>
        </div>)}
      </fieldset>
      {info.backend !== 'mlx' && <p className="field-editor-hint">⚠ {t.hfHint}</p>}
      <p className="field-editor-hint">{t.backend(info.models?.[quality] ?? info.model, info.backend === 'mlx')}</p>
      {error && <div className="benchmark-error">{error}</div>}
      <div className="field-editor-actions">
        {!starting && !canStart && <span className="ml-labeling-blocked">{!licenseAccepted ? t.needLicense : !chosenVideos.length ? t.needVideo : mode === 'free' && !freeReady ? t.needPoints : t.needClass}</span>}
        <button data-hint={t.cancelHint} type="button" className="secondary-button" onClick={onCancel}>{t.cancel}</button>
        <button data-hint={t.startHint} type="button" className="primary-button" onClick={() => void start()} disabled={!canStart}>{t.start}</button>
      </div>
    </section>
  </div>;
}
