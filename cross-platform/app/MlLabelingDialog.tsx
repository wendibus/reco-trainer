import { useEffect, useRef, useState } from 'react';

type Language = 'de' | 'en' | 'es' | 'fr';
type Rect = [number, number, number, number]; // x0, y0, x1, y1 as fractions of the image

export type MlLabelingVideo = { index: number; name: string; folder?: string; duration: number; width: number; height: number; known?: boolean; twin?: string | null };
export type MlLabelingInfo = {
  folder: string; videos: MlLabelingVideo[]; categories: string[]; prompts: Record<string, string[]>;
  backend: 'mlx' | 'torch'; model: string; licenseAccepted: boolean; licenseUrl: string; maxImages: number; projectCreated?: boolean;
  models?: { accurate: string; sam3?: string; fast: string }; thresholds?: Record<string, number>; vlmModels?: string[]; mlReady?: boolean; images: { all: number; unlabelled: number; candidates: number }; trainedClasses: string[]; activeModel?: { name?: string; size?: string } | null; tier: 'strong' | 'medium' | 'weak'; squadLimits?: Record<string, number>;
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
  threshold: string; thresholdHint: string; quality: string; qualityAccurate: string; qualitySam3: string; qualityFast: string; qualityHint: string; torchModel: (model: string) => string; hfHint: string; tileAll: string; tileAllHint: string; vlmModel: string; minShort: string; fullField: string; fullFieldHint: string; maxShort: string; backend: (model: string, mlx: boolean) => string;
  license: string; licenseLink: string; licenseHint: string; cancel: string; cancelHint: string; needLicense: string; needClass: string; licenseTitle: string; start: string; startHint: string; loading: string; previewFailed: string;
}> = {
  de: {
    title: 'Labeling', intro: 'Bilder automatisch markieren lassen und danach prüfen. Mehrere Methoden stimmen über jede Box ab.',
    folder: 'Ordner', video: 'Video', videos: 'Videos für dieses Labeling', videosHint: 'Die Bilder werden nach Länge auf die angekreuzten Videos verteilt. Der Bereich gilt für alle (feste Kamera).', autoTest: (n, own) => own ? `+ ${n} unabhängige Testbilder aus dem letzten angekreuzten Video` : `+ ${n} unabhängige Testbilder aus den letzten 15 % des Videos`, autoTestHint: 'Testbilder werden nie trainiert und dienen dem Modellvergleich. Etwa ein Fünftel der Trainingsbilder, mindestens 10.', needVideo: 'Mindestens ein Video ankreuzen.', position: 'Vorschau-Position', positionHint: 'Welches Bild des Videos als Vorschau gezeigt wird. Der Bereich gilt für alle Bilder.',
    regionHint: 'Rechteck aufziehen = Bereich wählen. Neu aufziehen ersetzt ihn.', freeHint: 'Freie Form: das Spielfeld und die Körbe umfahren oder Punkt für Punkt anklicken (mindestens 3). Markiert wird, wer mit den Füßen darin steht, und jeder Ball. Die Bilder bleiben vollständig.', modeRect: 'Rechteck', modeFree: 'Freie Form', undoPoint: 'Letzten Punkt entfernen', redraw: 'Neu zeichnen', needPoints: 'Mindestens 3 Punkte setzen oder den Bereich umfahren.', points: (n) => `${n} Punkte`, region: (w, h) => `Bereich: ${w} × ${h} px`, whole: 'Ganzes Bild', wholeHint: 'Setzt den Bereich auf das ganze Bild zurück.',
    count: 'Anzahl Bilder', countHint: 'So viele Bilder werden gleichmäßig über das ganze Video verteilt entnommen.',
    crop: 'Bilder auf den Bereich zuschneiden', cropHint: 'An: gespeichert wird nur der Ausschnitt (größere Objekte, eigene Kameraansicht). Aus: das ganze Bild wird gespeichert, markiert wird nur im Bereich.',
    classes: 'Klassen und Suchbegriffe (englisch, mit Komma getrennt)', promptHint: 'Kurze englische Begriffe funktionieren am besten, z. B. „basketball“ oder „referee“.',
    quality: 'SAM-Modell', qualityAccurate: 'Genau: SAM 3.1 (voll)', qualitySam3: 'Genau: SAM 3 (voll, zum Vergleich)', qualityFast: 'Schnell (klein)', torchModel: (model) => `SAM 3 (${model}, PyTorch) – SAM 3.1 gibt es hier nur auf Apple silicon`, hfHint: 'Die SAM-3-Gewichte sind bei Meta freigabepflichtig: vorher auf huggingface.co/facebook/sam3 Zugang beantragen und einmal „hf auth login“ im Terminal ausführen.', qualityHint: 'Genau nutzt das größte Modell in voller Genauigkeit (einmalig etwa 3,5 GB), Schnell ein stark verkleinertes (0,7 GB).', tileAll: 'Große Bereiche in Kacheln durchsuchen', tileAllHint: 'Sucht zusätzlich in überlappenden Ausschnitten – langsamer, findet aber kleine, weit entfernte Spieler. Der Ball wird immer in Kacheln gesucht.', vlmModel: 'Qwen', fullField: '🏟 Ganzes Spielfeld im Blick – Kaderlimit', fullFieldHint: 'Ist das ganze Feld im Bild, kann es nie mehr Spieler, Schiris, Bälle oder Körbe geben, als die Sportart erlaubt (Basketball: 10 Spieler, 2 Schiris, 1 Ball, 2 Körbe). Darüber hinaus bleiben nur die sichersten Boxen; solche Bilder werden zur Prüfung markiert. Ausnahme: Bälle mit zwei von drei Stimmen bleiben alle (z. B. beim Aufwärmen).', maxShort: 'max.', minShort: 'min.', threshold: 'Mindest-Sicherheit', thresholdHint: 'Niedriger findet mehr, aber auch mehr Fehltreffer. 0,30 ist ein guter Start.',
    backend: (model, mlx) => `Läuft lokal mit ${model} (${mlx ? 'MLX auf Apple silicon' : 'PyTorch'}). Beim ersten Start wird SAM 3 einmalig in eine eigene Umgebung installiert.`,
    license: 'Ich stimme der SAM License von Meta für die SAM-3-Gewichte zu.', licenseLink: 'Lizenz lesen', licenseHint: 'SAM 3 ist nicht Teil von Reco Trainer. Die Gewichte werden erst nach deiner Zustimmung geladen.',
    needLicense: 'Zum Starten oben der SAM License zustimmen.', needClass: 'Mindestens eine Klasse auswählen.', licenseTitle: 'Lizenz für SAM 3 (einmalig)', cancel: 'Abbrechen', cancelHint: 'Schließt das Fenster, ohne zu starten.', start: 'Labeling starten', startHint: 'Startet das Labeling mit den gewählten Methoden. Abbrechen ist jederzeit möglich, fertige Bilder bleiben.', loading: 'Lade Vorschau …', previewFailed: 'Vorschau konnte nicht geladen werden.',
  },
  en: {
    title: 'Labeling', intro: 'Have images labelled automatically, then review them. Several methods vote on every box.',
    folder: 'Folder', video: 'Video', videos: 'Videos for this labeling', videosHint: 'The images are spread over the ticked videos by length. The area applies to all of them (fixed camera).', autoTest: (n, own) => own ? `+ ${n} independent test images from the last ticked video` : `+ ${n} independent test images from the last 15 % of the video`, autoTestHint: 'Test images are never trained on and are used to compare models. About a fifth of the training images, at least 10.', needVideo: 'Tick at least one video.', position: 'Preview position', positionHint: 'Which image of the video is shown as preview. The area applies to all images.',
    regionHint: 'Drag a rectangle to choose the area. Dragging again replaces it.', freeHint: 'Free form: trace around the field and the hoops or goals, or click point by point (at least 3). People whose feet are inside and every ball are labelled. The images stay whole.', modeRect: 'Rectangle', modeFree: 'Free form', undoPoint: 'Remove last point', redraw: 'Draw again', needPoints: 'Set at least 3 points or trace the area.', points: (n) => `${n} points`, region: (w, h) => `Area: ${w} × ${h} px`, whole: 'Whole image', wholeHint: 'Resets the area to the whole image.',
    count: 'Number of images', countHint: 'This many images are taken, evenly spread over the whole video.',
    crop: 'Crop images to the area', cropHint: 'On: only the cut-out is stored (larger objects, its own camera view). Off: the whole image is stored, only the area is labelled.',
    classes: 'Classes and search terms (English, comma separated)', promptHint: 'Short English terms work best, e.g. “basketball” or “referee”.',
    quality: 'SAM model', qualityAccurate: 'Accurate: SAM 3.1 (full)', qualitySam3: 'Accurate: SAM 3 (full, to compare)', qualityFast: 'Fast (small)', torchModel: (model) => `SAM 3 (${model}, PyTorch) – SAM 3.1 is only available on Apple silicon here`, hfHint: 'The SAM 3 weights are gated by Meta: request access at huggingface.co/facebook/sam3 beforehand and run “hf auth login” once in a terminal.', qualityHint: 'Accurate uses the largest model at full precision (about 3.5 GB once), Fast a strongly reduced one (0.7 GB).', tileAll: 'Search large areas in tiles', tileAllHint: 'Also searches overlapping cut-outs – slower, but finds small, distant players. The ball is always searched in tiles.', vlmModel: 'Qwen', fullField: '🏟 Whole pitch in view – squad limit', fullFieldHint: 'With the whole field in the picture there can never be more players, referees, balls or hoops than the sport allows (basketball: 10 players, 2 referees, 1 ball, 2 hoops). Above that only the most confident boxes are kept, and such images are flagged for review. Exception: balls with two of three votes all stay (e.g. during warm-up).', maxShort: 'max.', minShort: 'min.', threshold: 'Minimum confidence', thresholdHint: 'Lower finds more, but also more false hits. 0.30 is a good start.',
    backend: (model, mlx) => `Runs locally with ${model} (${mlx ? 'MLX on Apple silicon' : 'PyTorch'}). On first use SAM 3 is installed once into its own environment.`,
    license: 'I agree to Meta’s SAM License for the SAM 3 weights.', licenseLink: 'Read the license', licenseHint: 'SAM 3 is not part of Reco Trainer. The weights are only downloaded after you agree.',
    needLicense: 'To start, agree to the SAM License above.', needClass: 'Select at least one class.', licenseTitle: 'SAM 3 license (once)', cancel: 'Cancel', cancelHint: 'Closes the window without starting.', start: 'Start labeling', startHint: 'Starts labeling with the chosen methods. You can cancel at any time; finished images are kept.', loading: 'Loading preview …', previewFailed: 'The preview could not be loaded.',
  },
  es: {
    title: 'Etiquetado', intro: 'Etiqueta imágenes automáticamente y revísalas después. Varios métodos votan sobre cada caja.',
    folder: 'Carpeta', video: 'Vídeo', videos: 'Vídeos para este etiquetado', videosHint: 'Las imágenes se reparten entre los vídeos marcados según su duración. La zona vale para todos (cámara fija).', autoTest: (n, own) => own ? `+ ${n} imágenes de prueba independientes del último vídeo marcado` : `+ ${n} imágenes de prueba independientes del último 15 % del vídeo`, autoTestHint: 'Las imágenes de prueba nunca se entrenan y sirven para comparar modelos. Aproximadamente un quinto de las de entrenamiento, al menos 10.', needVideo: 'Marca al menos un vídeo.', position: 'Posición de la vista previa', positionHint: 'Qué imagen del vídeo se muestra como vista previa. La zona vale para todas las imágenes.',
    regionHint: 'Arrastra un rectángulo para elegir la zona. Volver a arrastrar la sustituye.', freeHint: 'Forma libre: rodea el campo y las canastas o porterías, o haz clic punto a punto (al menos 3). Se etiqueta a quien tenga los pies dentro y cualquier balón. Las imágenes quedan completas.', modeRect: 'Rectángulo', modeFree: 'Forma libre', undoPoint: 'Quitar el último punto', redraw: 'Dibujar de nuevo', needPoints: 'Marca al menos 3 puntos o rodea la zona.', points: (n) => `${n} puntos`, region: (w, h) => `Zona: ${w} × ${h} px`, whole: 'Imagen completa', wholeHint: 'Restablece la zona a la imagen completa.',
    count: 'Número de imágenes', countHint: 'Se toman tantas imágenes, repartidas por todo el vídeo.',
    crop: 'Recortar las imágenes a la zona', cropHint: 'Sí: solo se guarda el recorte (objetos más grandes, vista de cámara propia). No: se guarda la imagen completa y solo se etiqueta la zona.',
    classes: 'Clases y términos de búsqueda (en inglés, separados por comas)', promptHint: 'Funcionan mejor términos cortos en inglés, p. ej. «basketball» o «referee».',
    quality: 'Modelo SAM', qualityAccurate: 'Preciso: SAM 3.1 (completo)', qualitySam3: 'Preciso: SAM 3 (completo, para comparar)', qualityFast: 'Rápido (pequeño)', torchModel: (model) => `SAM 3 (${model}, PyTorch) – SAM 3.1 aquí solo está disponible en Apple silicon`, hfHint: 'Los pesos de SAM 3 requieren aprobación de Meta: solicita acceso en huggingface.co/facebook/sam3 antes y ejecuta una vez «hf auth login» en una terminal.', qualityHint: 'Preciso usa el modelo más grande con precisión completa (unos 3,5 GB una vez), Rápido uno muy reducido (0,7 GB).', tileAll: 'Buscar zonas grandes por mosaicos', tileAllHint: 'Busca además en recortes solapados: más lento, pero encuentra jugadores pequeños y lejanos. El balón siempre se busca por mosaicos.', vlmModel: 'Qwen', fullField: '🏟 Todo el campo a la vista – límite de plantilla', fullFieldHint: 'Con todo el campo en la imagen nunca puede haber más jugadores, árbitros, balones o canastas de los que permite el deporte (baloncesto: 10 jugadores, 2 árbitros, 1 balón, 2 canastas). Por encima se conservan solo las cajas más seguras y esas imágenes se marcan para revisar. Excepción: los balones con dos de tres votos se conservan todos (p. ej. en el calentamiento).', maxShort: 'máx.', minShort: 'mín.', threshold: 'Confianza mínima', thresholdHint: 'Más bajo encuentra más, pero también más errores. 0,30 es un buen comienzo.',
    backend: (model, mlx) => `Se ejecuta localmente con ${model} (${mlx ? 'MLX en Apple silicon' : 'PyTorch'}). La primera vez SAM 3 se instala una vez en su propio entorno.`,
    license: 'Acepto la SAM License de Meta para los pesos de SAM 3.', licenseLink: 'Leer la licencia', licenseHint: 'SAM 3 no forma parte de Reco Trainer. Los pesos solo se descargan tras tu aceptación.',
    needLicense: 'Para empezar, acepta arriba la SAM License.', needClass: 'Selecciona al menos una clase.', licenseTitle: 'Licencia de SAM 3 (una vez)', cancel: 'Cancelar', cancelHint: 'Cierra la ventana sin iniciar.', start: 'Iniciar el etiquetado', startHint: 'Inicia el etiquetado con los métodos elegidos. Puedes cancelar en cualquier momento; las imágenes terminadas se conservan.', loading: 'Cargando vista previa …', previewFailed: 'No se pudo cargar la vista previa.',
  },
  fr: {
    title: 'Annotation', intro: 'Faites annoter les images automatiquement, puis vérifiez-les. Plusieurs méthodes votent sur chaque boîte.',
    folder: 'Dossier', video: 'Vidéo', videos: 'Vidéos pour cette annotation', videosHint: 'Les images sont réparties sur les vidéos cochées selon leur durée. La zone vaut pour toutes (caméra fixe).', autoTest: (n, own) => own ? `+ ${n} images de test indépendantes de la dernière vidéo cochée` : `+ ${n} images de test indépendantes des derniers 15 % de la vidéo`, autoTestHint: 'Les images de test ne sont jamais entraînées et servent à comparer les modèles. Environ un cinquième des images d’entraînement, au moins 10.', needVideo: 'Cochez au moins une vidéo.', position: 'Position de l’aperçu', positionHint: 'Quelle image de la vidéo sert d’aperçu. La zone vaut pour toutes les images.',
    regionHint: 'Tracez un rectangle pour choisir la zone. Le retracer la remplace.', freeHint: 'Forme libre : entourez le terrain et les paniers ou buts, ou cliquez point par point (au moins 3). Sont annotés les personnes dont les pieds sont dedans et tous les ballons. Les images restent entières.', modeRect: 'Rectangle', modeFree: 'Forme libre', undoPoint: 'Retirer le dernier point', redraw: 'Redessiner', needPoints: 'Placez au moins 3 points ou entourez la zone.', points: (n) => `${n} points`, region: (w, h) => `Zone : ${w} × ${h} px`, whole: 'Image entière', wholeHint: 'Remet la zone sur l’image entière.',
    count: 'Nombre d’images', countHint: 'Autant d’images sont prises, réparties sur toute la vidéo.',
    crop: 'Recadrer les images sur la zone', cropHint: 'Activé : seul le recadrage est enregistré (objets plus grands, vue de caméra propre). Désactivé : l’image entière est enregistrée, seule la zone est annotée.',
    classes: 'Classes et termes de recherche (en anglais, séparés par des virgules)', promptHint: 'Des termes anglais courts fonctionnent le mieux, p. ex. « basketball » ou « referee ».',
    quality: 'Modèle SAM', qualityAccurate: 'Précis : SAM 3.1 (complet)', qualitySam3: 'Précis : SAM 3 (complet, pour comparer)', qualityFast: 'Rapide (petit)', torchModel: (model) => `SAM 3 (${model}, PyTorch) – SAM 3.1 n’est disponible ici que sur Apple silicon`, hfHint: 'Les poids SAM 3 sont soumis à l’accord de Meta : demandez l’accès sur huggingface.co/facebook/sam3 au préalable et exécutez une fois « hf auth login » dans un terminal.', qualityHint: 'Précis utilise le plus grand modèle en pleine précision (environ 3,5 Go une fois), Rapide un modèle très réduit (0,7 Go).', tileAll: 'Chercher les grandes zones par tuiles', tileAllHint: 'Cherche aussi dans des découpes qui se chevauchent : plus lent, mais trouve les joueurs petits et lointains. Le ballon est toujours cherché par tuiles.', vlmModel: 'Qwen', fullField: '🏟 Tout le terrain en vue – limite d’effectif', fullFieldHint: 'Avec tout le terrain dans l’image, il ne peut jamais y avoir plus de joueurs, d’arbitres, de ballons ou de paniers que le sport ne le permet (basket : 10 joueurs, 2 arbitres, 1 ballon, 2 paniers). Au-delà, seules les boîtes les plus sûres sont gardées et ces images sont signalées. Exception : les ballons qui ont deux voix sur trois restent tous (p. ex. à l’échauffement).', maxShort: 'max.', minShort: 'min.', threshold: 'Confiance minimale', thresholdHint: 'Plus bas trouve plus, mais aussi plus d’erreurs. 0,30 est un bon départ.',
    backend: (model, mlx) => `Fonctionne localement avec ${model} (${mlx ? 'MLX sur Apple silicon' : 'PyTorch'}). À la première utilisation, SAM 3 est installé une fois dans son propre environnement.`,
    license: 'J’accepte la SAM License de Meta pour les poids SAM 3.', licenseLink: 'Lire la licence', licenseHint: 'SAM 3 ne fait pas partie de Reco Trainer. Les poids ne sont téléchargés qu’après votre accord.',
    needLicense: 'Pour lancer, acceptez la SAM License ci-dessus.', needClass: 'Sélectionnez au moins une classe.', licenseTitle: 'Licence SAM 3 (une fois)', cancel: 'Annuler', cancelHint: 'Ferme la fenêtre sans démarrer.', start: 'Lancer l’annotation', startHint: 'Lance l’annotation avec les méthodes choisies. Annulation possible à tout moment ; les images terminées sont conservées.', loading: 'Chargement de l’aperçu …', previewFailed: 'L’aperçu n’a pas pu être chargé.',
  },
};

/** Where the images come from and which methods vote. */
const VOTE: Record<Language, {
  images: string; fromProject: string; fromVideos: string; projectHint: string; videosHint: string; scope: Record<'all' | 'unlabelled' | 'candidates', string>; chooseFolder: string; otherFolder: string; noVideos: string; noImages: string;
  methods: string; sam: string; samHint: string; own: (classes: string) => string; activeModel: (name: string) => string; ballNeedsModel: string; ballNeedsModelHint: string; base: string; modelHint: string; baseHint: string; qwen: string; qwenHint: string; needsSetup: string; needMethod: string;
  rule: Record<'three' | 'two' | 'qwenOne' | 'one', string>;
}> = {
  de: {
    images: 'Welche Bilder?', fromProject: 'Bilder im Projekt', fromVideos: 'Neue aus Videos', projectHint: 'Vorhandene Boxen bleiben unverändert. Ergänzt werden nur Klassen, die auf einem Bild noch fehlen; die Feldgrenzen gelten.', videosHint: 'Entnimmt den Videos eines Ordners neue Bilder, auf Wunsch nur aus einem Bereich, und legt sie zur Prüfung vor.',
    scope: { all: 'Alle Bilder', unlabelled: 'Nur Bilder ohne Boxen', candidates: 'Nur ungeprüfte Kandidaten' }, chooseFolder: 'Ordner mit Videos wählen …', otherFolder: 'Anderer Ordner …', noVideos: 'Zuerst einen Ordner mit Videos wählen.', noImages: 'In dieser Auswahl ist kein Bild.',
    methods: 'Wer stimmt ab?', sam: 'SAM 3', samHint: 'Findet Objekte nach englischen Suchbegriffen. Gründlich, aber langsam; braucht eine gute Grafikkarte oder Apple silicon.',
    own: (classes) => `Eigenes Modell (${classes})`, activeModel: (name) => `Aktives Modell: ${name}`, ballNeedsModel: 'Ball nur, wenn dein Modell ihn auch findet', ballNeedsModelHint: 'Ein Ball, den nur SAM 3 findet, wird weggelassen. Das spart fast alle falschen Bälle; dafür fehlen manche sehr kleine.', base: 'RF-DETR-Basismodell (Personen und Ball)', modelHint: 'Dein aktives trainiertes Modell. Schnell. Bei Klassen, die es nie gelernt hat, enthält es sich.', baseHint: 'Solange kein eigenes Modell trainiert ist. Erkennt Personen nur allgemein als Spieler; zu Torwart und Schiedsrichter enthält es sich.',
    qwen: 'Qwen', qwenHint: 'Ein lokales Sprach-Bild-Modell schaut sich einzelne Boxen an. Es wird einmalig geladen (Qwen4 35B: 37 GB, Qwen3.6 35B: 23 GB, 9B: 6,6 GB, 4B: 3,4 GB).', needsSetup: 'Dafür zuerst „ML einrichten“.', needMethod: 'SAM 3 oder das Modell auswählen: Qwen prüft nur, es sucht nicht selbst.',
    rule: { three: 'Die Mehrheit entscheidet: Finden beide eine Box, gilt sie. Findet sie nur einer, gibt Qwen den Ausschlag.', two: 'Finden beide eine Box, gilt sie. Findet sie nur einer, bleibt sie stehen und das Bild wird zur Prüfung markiert.', qwenOne: 'Qwen prüft jede gefundene Box und entfernt falsche.', one: 'Nur eine Methode: Es wird nicht abgestimmt.' },
  },
  en: {
    images: 'Which images?', fromProject: 'Images in the project', fromVideos: 'New ones from videos', projectHint: 'Existing boxes stay as they are. Only classes an image does not have yet are added; the field boundary applies.', videosHint: 'Takes new images from the videos of a folder, from one area if you like, and queues them for review.',
    scope: { all: 'All images', unlabelled: 'Only images without boxes', candidates: 'Only unreviewed candidates' }, chooseFolder: 'Choose a folder with videos …', otherFolder: 'Another folder …', noVideos: 'Choose a folder with videos first.', noImages: 'This selection has no images.',
    methods: 'Who votes?', sam: 'SAM 3', samHint: 'Finds objects by English search terms. Thorough but slow; needs a good graphics card or Apple silicon.',
    own: (classes) => `Your own model (${classes})`, activeModel: (name) => `Active model: ${name}`, ballNeedsModel: 'Ball only when your model finds it too', ballNeedsModelHint: 'A ball only SAM 3 finds is left out. This removes almost all false balls; some very small ones are missed.', base: 'RF-DETR base model (people and ball)', modelHint: 'Your active trained model. Fast. It abstains for classes it never learned.', baseHint: 'Used until you have trained a model. It only knows people in general, as players; it abstains on goalkeepers and referees.',
    qwen: 'Qwen', qwenHint: 'A local vision-language model looks at single boxes. Downloaded once (Qwen4 35B: 37 GB, Qwen3.6 35B: 23 GB, 9B: 6.6 GB, 4B: 3.4 GB).', needsSetup: 'Run “Set up ML” first.', needMethod: 'Select SAM 3 or the model: Qwen only checks, it does not search.',
    rule: { three: 'The majority decides: a box both find counts. If only one finds it, Qwen has the deciding vote.', two: 'A box both find counts. If only one finds it, it stays and the image is flagged for review.', qwenOne: 'Qwen checks every box found and removes wrong ones.', one: 'Only one method: there is no vote.' },
  },
  es: {
    images: '¿Qué imágenes?', fromProject: 'Imágenes del proyecto', fromVideos: 'Nuevas de vídeos', projectHint: 'Las cajas existentes no cambian. Solo se añaden las clases que faltan en una imagen; se aplican los límites del campo.', videosHint: 'Toma imágenes nuevas de los vídeos de una carpeta, si quieres solo de una zona, y las pone en cola para revisar.',
    scope: { all: 'Todas las imágenes', unlabelled: 'Solo imágenes sin cajas', candidates: 'Solo candidatas sin revisar' }, chooseFolder: 'Elegir una carpeta con vídeos …', otherFolder: 'Otra carpeta …', noVideos: 'Elige primero una carpeta con vídeos.', noImages: 'No hay imágenes en esta selección.',
    methods: '¿Quién vota?', sam: 'SAM 3', samHint: 'Encuentra objetos por términos en inglés. Minucioso pero lento; necesita una buena tarjeta gráfica o Apple silicon.',
    own: (classes) => `Tu propio modelo (${classes})`, activeModel: (name) => `Modelo activo: ${name}`, ballNeedsModel: 'Balón solo si tu modelo también lo encuentra', ballNeedsModelHint: 'Un balón que solo encuentra SAM 3 se omite. Así desaparecen casi todos los balones falsos; faltan algunos muy pequeños.', base: 'Modelo base RF-DETR (personas y balón)', modelHint: 'Tu modelo entrenado activo. Rápido. Se abstiene en las clases que nunca aprendió.', baseHint: 'Mientras no hayas entrenado un modelo. Solo reconoce personas en general, como jugadores; se abstiene con porteros y árbitros.',
    qwen: 'Qwen', qwenHint: 'Un modelo local de visión y lenguaje mira cajas concretas. Se descarga una vez (Qwen4 35B: 37 GB, Qwen3.6 35B: 23 GB, 9B: 6,6 GB, 4B: 3,4 GB).', needsSetup: 'Primero «Configurar ML».', needMethod: 'Selecciona SAM 3 o el modelo: Qwen solo revisa, no busca.',
    rule: { three: 'Decide la mayoría: si ambos encuentran una caja, vale. Si solo la encuentra uno, decide Qwen.', two: 'Si ambos encuentran una caja, vale. Si solo la encuentra uno, se conserva y la imagen se marca para revisar.', qwenOne: 'Qwen revisa cada caja encontrada y quita las erróneas.', one: 'Un solo método: no hay votación.' },
  },
  fr: {
    images: 'Quelles images ?', fromProject: 'Images du projet', fromVideos: 'Nouvelles depuis des vidéos', projectHint: 'Les boîtes existantes ne changent pas. Seules les classes absentes d’une image sont ajoutées ; les limites du terrain s’appliquent.', videosHint: 'Prend de nouvelles images dans les vidéos d’un dossier, d’une seule zone si vous voulez, et les met en file de vérification.',
    scope: { all: 'Toutes les images', unlabelled: 'Seulement les images sans boîtes', candidates: 'Seulement les candidates non vérifiées' }, chooseFolder: 'Choisir un dossier de vidéos …', otherFolder: 'Autre dossier …', noVideos: 'Choisissez d’abord un dossier de vidéos.', noImages: 'Cette sélection ne contient aucune image.',
    methods: 'Qui vote ?', sam: 'SAM 3', samHint: 'Trouve les objets à partir de termes anglais. Minutieux mais lent ; demande une bonne carte graphique ou Apple silicon.',
    own: (classes) => `Votre propre modèle (${classes})`, activeModel: (name) => `Modèle actif : ${name}`, ballNeedsModel: 'Ballon seulement si votre modèle le trouve aussi', ballNeedsModelHint: 'Un ballon que seul SAM 3 trouve est omis. Cela supprime presque tous les faux ballons ; quelques très petits manquent.', base: 'Modèle de base RF-DETR (personnes et ballon)', modelHint: 'Votre modèle entraîné actif. Rapide. Il s’abstient pour les classes qu’il n’a jamais apprises.', baseHint: 'Tant que vous n’avez pas entraîné de modèle. Il ne reconnaît que des personnes en général, comme joueurs ; il s’abstient pour les gardiens et arbitres.',
    qwen: 'Qwen', qwenHint: 'Un modèle vision-langage local examine des boîtes précises. Téléchargé une fois (Qwen4 35B : 37 Go, Qwen3.6 35B : 23 Go, 9B : 6,6 Go, 4B : 3,4 Go).', needsSetup: 'D’abord « Configurer le ML ».', needMethod: 'Sélectionnez SAM 3 ou le modèle : Qwen vérifie seulement, il ne cherche pas.',
    rule: { three: 'La majorité décide : une boîte trouvée par les deux est retenue. Si un seul la trouve, Qwen tranche.', two: 'Une boîte trouvée par les deux est retenue. Si un seul la trouve, elle reste et l’image est signalée.', qwenOne: 'Qwen vérifie chaque boîte trouvée et retire les fausses.', one: 'Une seule méthode : pas de vote.' },
  },
};

/** The side-panel entry that opens the dialog. */
export const mlLabelingSection: Record<Language, { title: string; button: string; detail: string; hint: string; quickStart: string }> = {
  de: { title: 'Labeling', button: 'Bilder markieren …', detail: 'SAM 3, dein Modell und Qwen stimmen über jede Box ab. Für Bilder im Projekt oder neue aus Videos.', hint: 'Öffnet die Auswahl: welche Bilder, welche Klassen und welche Methoden.', quickStart: 'Direkt loslegen: Arbeitsordner mit Videos wählen. Das Projekt wird angelegt, Trainings- und Testbilder samt Boxen entstehen automatisch.' },
  en: { title: 'Labeling', button: 'Label images …', detail: 'SAM 3, your model and Qwen vote on every box. For images in the project or new ones from videos.', hint: 'Opens the choices: which images, which classes and which methods.', quickStart: 'Start right away: choose a working folder with videos. The project is created, with training and test images and their boxes.' },
  es: { title: 'Etiquetado', button: 'Etiquetar imágenes …', detail: 'SAM 3, tu modelo y Qwen votan sobre cada caja. Para imágenes del proyecto o nuevas de vídeos.', hint: 'Abre las opciones: qué imágenes, qué clases y qué métodos.', quickStart: 'Empieza ya: elige una carpeta de trabajo con vídeos. Se crea el proyecto con imágenes de entrenamiento y de prueba y sus cajas.' },
  fr: { title: 'Annotation', button: 'Annoter des images …', detail: 'SAM 3, votre modèle et Qwen votent sur chaque boîte. Pour les images du projet ou de nouvelles depuis des vidéos.', hint: 'Ouvre les choix : quelles images, quelles classes et quelles méthodes.', quickStart: 'Commencez tout de suite : choisissez un dossier de travail avec des vidéos. Le projet est créé, avec des images d’entraînement et de test et leurs boîtes.' },
};

/** Choose the images, the classes and the voting methods, then start the "ml-labeling" job. */
export default function MlLabelingDialog({ language, api, info, categoryName, onChooseFolder, onCancel, onStart }: {
  language: Language; api: string; info: MlLabelingInfo; categoryName: (name: string) => string; onChooseFolder: () => Promise<void>; onCancel: () => void;
  onStart: (payload: Record<string, unknown>) => Promise<void>;
}) {
  const t = TEXT[language];
  const v = VOTE[language];
  const hasVideos = info.videos.length > 0;
  const [source, setSource] = useState<'project' | 'videos'>(hasVideos || !info.images.all ? 'videos' : 'project');
  const [scope, setScope] = useState<'all' | 'unlabelled' | 'candidates'>('all');
  // Without a capable graphics card SAM 3 would take minutes per image: leave it to the detector there.
  const [useSam, setUseSam] = useState(info.tier !== 'weak' || !info.mlReady);
  const [useModel, setUseModel] = useState(Boolean(info.mlReady));
  const [ballNeedsModel, setBallNeedsModel] = useState(true);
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
  const [vlmCheck, setVlmCheck] = useState(Boolean(info.mlReady) && info.tier !== 'weak');
  const [vlmModel, setVlmModel] = useState(info.vlmModels?.[0] ?? 'qwen4-35b-a3b-vlm');
  const [selected, setSelected] = useState<string[]>(() => info.categories.filter((name) => !DEFAULT_OFF.has(name)));
  const [prompts, setPrompts] = useState<Record<string, string>>(() => Object.fromEntries(info.categories.map((name) => [name, (info.prompts[name] ?? [name]).join(', ')])));
  const [licenseAccepted, setLicenseAccepted] = useState(info.licenseAccepted);
  const [imageState, setImageState] = useState<'loading' | 'ready' | 'failed'>('loading');
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const imageRef = useRef<HTMLImageElement | null>(null);
  const video = info.videos[videoIndex] ?? info.videos[0] ?? { index: 0, name: '', duration: 0, width: 1, height: 1 };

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
  const qwen = vlmCheck && Boolean(info.mlReady);
  const rule = useSam && useModel ? (qwen ? v.rule.three : v.rule.two) : qwen ? v.rule.qwenOne : v.rule.one;
  const blocked = source === 'videos' && !hasVideos ? v.noVideos : source === 'project' && !info.images[scope] ? v.noImages
    : !useSam && !useModel ? v.needMethod : useSam && !licenseAccepted ? t.needLicense
    : source === 'videos' && !chosenVideos.length ? t.needVideo : source === 'videos' && mode === 'free' && !freeReady ? t.needPoints
    : !selected.length ? t.needClass : null;
  const canStart = !starting && !blocked;

  async function start() {
    if (!canStart) return;
    setStarting(true);
    setError(null);
    try {
      await onStart({
        source, scope, methods: [...(useSam ? ['sam3'] : []), ...(useModel ? ['model'] : [])],
        ...(source === 'videos' ? { video: video.index, videos: info.videos.map((item) => item.index).filter((index) => chosenVideos.includes(index)), autoTest, region: pixels, polygon: polygonPixels, count, crop } : {}), quality, tileAll, thresholds, fullField, limits: fullField ? Object.fromEntries(selected.filter((name) => limits[name]).map((name) => [name, limits[name]])) : {}, vlmCheck: qwen, vlmModel, licenseAccepted, ballNeedsModel,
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
      <fieldset className="ml-labeling-classes">
        <legend>1 · {v.images}</legend>
        <div className="ml-labeling-source">
          <div className="segmented" role="group">
            <button data-hint={v.projectHint} type="button" className={source === 'project' ? 'active' : ''} aria-pressed={source === 'project'} onClick={() => setSource('project')} disabled={!info.images.all}>{v.fromProject}</button>
            <button data-hint={v.videosHint} type="button" className={source === 'videos' ? 'active' : ''} aria-pressed={source === 'videos'} onClick={() => setSource('videos')}>{v.fromVideos}</button>
          </div>
          {source === 'project' && <select aria-label={v.images} value={scope} onChange={(event) => setScope(event.target.value as typeof scope)}>{(['all', 'unlabelled', 'candidates'] as const).map((name) => <option key={name} value={name}>{v.scope[name]} ({info.images[name]})</option>)}</select>}
          {source === 'videos' && hasVideos && <span className="field-editor-status">📁 {info.folder}</span>}
          {source === 'videos' && <button data-hint={v.videosHint} type="button" className={hasVideos ? 'secondary-button' : 'primary-button'} onClick={() => void onChooseFolder()}>{hasVideos ? v.otherFolder : v.chooseFolder}</button>}
        </div>
        {source === 'project' && <small>{v.projectHint}</small>}
      </fieldset>
      {source === 'videos' && hasVideos && <>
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
        {mode === 'rect' && <label className="cuda-toggle" data-hint={t.cropHint}><input type="checkbox" checked={crop} onChange={(event) => setCrop(event.target.checked)} />{t.crop}</label>}
      </div>
      {info.videos.length > 1 && <fieldset className="ml-labeling-classes" data-hint={t.videosHint}>
        <legend>{t.videos}</legend>
        <div className="ml-labeling-videos">{info.videos.map((item) => <label key={item.index} className="cuda-toggle"><input type="checkbox" checked={chosenVideos.includes(item.index)} onChange={(event) => setChosenVideos((current) => event.target.checked ? [...current, item.index] : current.filter((index) => index !== item.index))} />{item.name} <small>({Math.max(1, Math.round(item.duration / 60))} min)</small></label>)}</div>
      </fieldset>}
      <label className="cuda-toggle ml-labeling-autotest" data-hint={t.autoTestHint}><input type="checkbox" checked={autoTest} onChange={(event) => setAutoTest(event.target.checked)} />{t.autoTest(testCount, ownTestVideo)}</label>
      </>}
      <fieldset className="ml-labeling-classes">
        <legend>2 · {v.methods}</legend>
        <div className="ml-labeling-voters">
          <div className={`ml-labeling-voter${useSam ? ' active' : ''}`}>
            <label data-hint={v.samHint}><input type="checkbox" checked={useSam} onChange={(event) => setUseSam(event.target.checked)} />{v.sam}</label>
            <small>{v.samHint}</small>
            {useSam && <>
              {info.backend === 'mlx' ? <label className="ml-labeling-field" data-hint={t.qualityHint}>{t.quality}<select value={quality} onChange={(event) => setQuality(event.target.value as 'accurate' | 'sam3' | 'fast')}><option value="accurate">{t.qualityAccurate}</option>{info.models?.sam3 && info.models.sam3 !== info.models.accurate && <option value="sam3">{t.qualitySam3}</option>}<option value="fast">{t.qualityFast}</option></select></label> : <span className="field-editor-status" data-hint={t.hfHint}>{t.torchModel(info.model)}</span>}
              <label className="cuda-toggle" data-hint={t.tileAllHint}><input type="checkbox" checked={tileAll} onChange={(event) => setTileAll(event.target.checked)} />{t.tileAll}</label>
            </>}
          </div>
          <div className={`ml-labeling-voter${useModel ? ' active' : ''}`}>
            <label data-hint={info.mlReady ? undefined : v.needsSetup}><input type="checkbox" checked={useModel} disabled={!info.mlReady} onChange={(event) => setUseModel(event.target.checked)} />{info.trainedClasses.length ? v.own(info.trainedClasses.map(categoryName).join(', ')) : v.base}</label>
            <small>{!info.mlReady ? v.needsSetup : info.trainedClasses.length ? v.modelHint : v.baseHint}</small>
            {info.mlReady && info.trainedClasses.length > 0 && info.activeModel?.name && <small className="ml-labeling-active-model">{v.activeModel(info.activeModel.size ? `${info.activeModel.name} (${info.activeModel.size})` : info.activeModel.name)}</small>}
            {useModel && useSam && info.trainedClasses.some((name) => name === 'ball' || name === 'puck') && selected.some((name) => name === 'ball' || name === 'puck') && <label className="ml-labeling-switch" data-hint={v.ballNeedsModelHint}><input type="checkbox" checked={ballNeedsModel} onChange={(event) => setBallNeedsModel(event.target.checked)} />{v.ballNeedsModel}</label>}
          </div>
          <div className={`ml-labeling-voter${qwen ? ' active' : ''}`}>
            <label data-hint={info.mlReady ? undefined : v.needsSetup}><input type="checkbox" checked={qwen} disabled={!info.mlReady} onChange={(event) => setVlmCheck(event.target.checked)} />{v.qwen}</label>
            <small>{info.mlReady ? v.qwenHint : v.needsSetup}</small>
              {qwen && <label className="ml-labeling-field">{t.vlmModel}<select value={vlmModel} onChange={(event) => setVlmModel(event.target.value)}>{(info.vlmModels ?? ['qwen4-35b-a3b-vlm']).map((name) => <option key={name} value={name}>{name.replace('-vlm', '').replace('qwen', 'Qwen')}</option>)}</select></label>}
          </div>
        </div>
        {(useSam || useModel) && <p className="ml-labeling-rule">{rule}</p>}
      </fieldset>
      {useSam && !info.licenseAccepted && <div className={`ml-labeling-license${licenseAccepted ? ' accepted' : ''}`}>
        <strong>{t.licenseTitle}</strong>
        <label data-hint={t.licenseHint}><input type="checkbox" checked={licenseAccepted} onChange={(event) => setLicenseAccepted(event.target.checked)} /> {t.license}</label>
        <small>{t.licenseHint} <a href={info.licenseUrl} target="_blank" rel="noreferrer">{t.licenseLink}</a></small>
      </div>}
      <label className="cuda-toggle ml-labeling-autotest" data-hint={t.fullFieldHint}><input type="checkbox" checked={fullField} onChange={(event) => setFullField(event.target.checked)} />{t.fullField}</label>
      <fieldset className="ml-labeling-classes" data-hint={t.promptHint}>
        <legend>3 · {t.classes} · {t.threshold}</legend>
        {info.categories.map((name) => <div key={name} className="ml-labeling-class">
          <label className="cuda-toggle"><input type="checkbox" checked={selected.includes(name)} onChange={(event) => setSelected((current) => event.target.checked ? [...current, name] : current.filter((item) => item !== name))} />{categoryName(name)}</label>
          <input type="text" value={prompts[name] ?? ''} disabled={!useSam || !selected.includes(name)} onChange={(event) => setPrompts((current) => ({ ...current, [name]: event.target.value }))} />
          {fullField && <label className="ml-labeling-threshold" data-hint={t.fullFieldHint}>{t.maxShort}<input type="number" min="1" max="99" step="1" value={limits[name] ?? ''} placeholder="–" disabled={!selected.includes(name)} onChange={(event) => setLimits((current) => { const value = Math.round(Number(event.target.value)); const next = { ...current }; if (value > 0) next[name] = Math.min(99, value); else delete next[name]; return next; })} /></label>}
          <label className="ml-labeling-threshold" data-hint={t.thresholdHint}>{t.minShort}<input type="number" min="0.05" max="0.95" step="0.05" value={thresholds[name] ?? 0.35} disabled={!selected.includes(name)} onChange={(event) => setThresholds((current) => ({ ...current, [name]: Math.min(0.95, Math.max(0.05, Number(event.target.value) || 0.35)) }))} /></label>
        </div>)}
      </fieldset>
      {useSam && info.backend !== 'mlx' && <p className="field-editor-hint">⚠ {t.hfHint}</p>}
      {useSam && <p className="field-editor-hint">{t.backend(info.models?.[quality] ?? info.model, info.backend === 'mlx')}</p>}
      {error && <div className="benchmark-error">{error}</div>}
      <div className="field-editor-actions">
        {!starting && blocked && <span className="ml-labeling-blocked">{blocked}</span>}
        <button data-hint={t.cancelHint} type="button" className="secondary-button" onClick={onCancel}>{t.cancel}</button>
        <button data-hint={t.startHint} type="button" className="primary-button" onClick={() => void start()} disabled={!canStart}>{t.start}</button>
      </div>
    </section>
  </div>;
}
