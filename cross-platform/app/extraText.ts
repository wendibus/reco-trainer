export type ExtraLanguage = 'de' | 'en' | 'es' | 'fr';

export type ExtraText = {
  refine: string;
  onnx: string; coreml: string;
  fieldSet: string; fieldEdit: string; fieldNudge: string; notNow: string;
  fieldVideo: (video: string) => string; fieldRemove: string; fieldRemoveConfirm: string; fieldApplyAll: (count: number) => string; fieldPerVideo: string;
  showFolder: string;
  exportDataset: string;
  anonTrain: string; anonTrainHint: string; anonTrainOff: string;
  consistency: string; flagDetector: string; flagVanished: string; flagVlm: string;
  importLabels: string; importLabelsCandidates: string; importDataset: string;
  importOnnx: string;
  editorIntro: string;
  zoomIn: string; zoomOut: string; zoomHint: string; pointLabel: (index: number) => string;
  clearView: string; clearViewHint: string; clearViewWait: string;
  autoFind: string; autoFinding: string; autoDone: (points: number) => string; hideAreas: string; hideDone: string; hideClear: string; hideHint: string; autoHint: string;
  pointPrompt: (index: number) => string; crossing: string;
  pointCount: (count: number) => string; removeLast: string; reset: string; frameMissing: string; cancel: string; save: string; close: string;
};

export const extraText: Record<ExtraLanguage, ExtraText> = {
  de: {
    refine: 'Boxen mit OpenCV verfeinern',
    onnx: 'CPU-Modell (ONNX)', coreml: 'Apple-Modell (Core ML)',
    fieldSet: 'Spielfeld festlegen', fieldEdit: 'Spielfeld bearbeiten',
    fieldRemove: 'Spielfeldgrenze entfernen', fieldRemoveConfirm: 'Wirklich entfernen?',
    fieldVideo: (video) => `Gilt für das Video „${video || 'ohne Namen'}“`, fieldApplyAll: (count) => `Für alle ${count} Videos übernehmen`, fieldPerVideo: 'Jedes Video (jede Kameraposition) hat eine eigene Spielfeldgrenze.', fieldNudge: 'Für dieses Video ist noch kein Spielfeld markiert. Markieren, damit automatisches Markieren nur Personen auf dem Feld berücksichtigt.', notNow: 'Nicht jetzt',
    showFolder: 'Trainingsordner anzeigen',
    exportDataset: 'Datensatz exportieren',
    anonTrain: 'Anonymisierte Trainingsbilder', anonTrainHint: 'Dieser Anteil der Trainingsbilder wird mit weichgezeichneten Köpfen trainiert, wie im anonymisierten Export. So erkennt das Modell Personen auch auf solchen Bildern.', anonTrainOff: 'aus',
    consistency: 'Konsistenz prüfen', flagDetector: 'Zweiter Detektor uneinig', flagVanished: 'Spieler fehlen plötzlich', flagVlm: 'VLM: Boxen prüfen',
    importLabels: 'Labels importieren', importDataset: 'Datensatz importieren', importLabelsCandidates: 'Als Vorschläge',
    importOnnx: 'ONNX-Modell importieren',
    clearView: 'Spieler ausblenden', clearViewHint: 'Setzt das Bild aus bis zu 25 Momenten des Videos zusammen. Wer sich bewegt, verschwindet, genau wie eingeblendete Titel. Ausschalten zeigt das Originalbild. Bei einer Kamera, die sich bewegt, besser ausschalten.', clearViewWait: 'Spieler werden ausgeblendet …',
    autoFind: 'Automatisch finden', autoFinding: 'Suche …', autoDone: (n) => `Spielfeld gefunden (${n} Punkte). Prüfe die Ränder und ziehe Punkte bei Bedarf.`, hideAreas: 'Bereiche ausblenden', hideDone: 'Fertig', hideClear: 'Ausblendungen löschen', hideHint: 'Zieh im Bild Rechtecke über Störendes (Zuschauer, Nachbarfeld, Netze, Bank). Die Suche ignoriert sie.', autoHint: 'Sucht nur den Rand des Spielfelds, ohne Linien oder Sportart. Du kannst das Ergebnis danach per Hand anpassen.',
    editorIntro: 'Klicke der Reihe nach auf den Spielfeldrand. Läuft das Feld aus dem Bild, setze den Punkt an den Bildrand. Ziehen verschiebt einen Punkt, Doppelklick entfernt ihn.',
    zoomIn: 'Vergrößern', zoomOut: 'Verkleinern', zoomHint: 'Auch mit Strg oder ⌘ und dem Mausrad. Scrollen verschiebt das Bild.', pointLabel: (index) => `Punkt ${index}, mit Pfeiltasten verschieben, mit Entf löschen`,
    pointPrompt: (index) => `Punkt ${index} setzen (mindestens 4)`, crossing: 'Die Kanten kreuzen sich – bitte die Punkte der Reihe nach am Rand entlang setzen.',
    pointCount: (count) => "Punkte: {n}".replace('{n}', String(count)), removeLast: "Letzten Punkt entfernen", reset: 'Zurücksetzen', frameMissing: 'Frame fehlt', cancel: 'Abbrechen', save: 'Speichern', close: 'Schließen',
  },
  en: {
    refine: 'Refine boxes with OpenCV',
    onnx: 'CPU model (ONNX)', coreml: 'Apple model (Core ML)',
    fieldSet: 'Set field boundaries', fieldEdit: 'Edit field boundaries',
    fieldRemove: 'Remove field boundary', fieldRemoveConfirm: 'Really remove?',
    fieldVideo: (video) => `Applies to the video “${video || 'without a name'}”`, fieldApplyAll: (count) => `Use for all ${count} videos`, fieldPerVideo: 'Every video (every camera position) has its own field boundary.', fieldNudge: 'No field is marked for this video yet. Mark it so auto-label only considers people standing on the field.', notNow: 'Not now',
    showFolder: 'Show training folder',
    exportDataset: 'Export dataset',
    anonTrain: 'Anonymized training images', anonTrainHint: 'This share of the training images is trained with blurred heads, as in the anonymized export, so the model also recognizes people on such images.', anonTrainOff: 'off',
    consistency: 'Check consistency', flagDetector: 'Second detector disagrees', flagVanished: 'Players suddenly missing', flagVlm: 'VLM: check boxes',
    importLabels: 'Import labels', importDataset: 'Import dataset', importLabelsCandidates: 'As suggestions',
    importOnnx: 'Import ONNX model',
    clearView: 'Hide players', clearViewHint: 'Puts the picture together from up to 25 moments of the video. Whatever moves disappears, and so do titles. Switch it off to see the original picture. Better off when the camera moves.', clearViewWait: 'Hiding players …',
    autoFind: 'Find automatically', autoFinding: 'Searching …', autoDone: (n) => `Field found (${n} points). Check the edges and drag points if needed.`, hideAreas: 'Hide areas', hideDone: 'Done', hideClear: 'Clear hidden areas', hideHint: 'Drag rectangles over anything that gets in the way (spectators, neighbouring court, nets, bench). The search ignores them.', autoHint: 'Only looks for the edge of the field, no lines and no sport. Adjust the result by hand afterwards.',
    editorIntro: 'Click along the edge of the field, in order. Where the field leaves the picture, put the point on the picture edge. Drag a point to move it, double-click to remove it.',
    zoomIn: 'Zoom in', zoomOut: 'Zoom out', zoomHint: 'Also with Ctrl or ⌘ and the mouse wheel. Scroll to move the picture.', pointLabel: (index) => `Point ${index}, arrow keys move it, Delete removes it`,
    pointPrompt: (index) => `Place point ${index} (at least 4)`, crossing: 'The edges cross - please place the points in order along the edge.',
    pointCount: (count) => "Points: {n}".replace('{n}', String(count)), removeLast: "Remove last point", reset: 'Reset', frameMissing: 'Frame is missing', cancel: 'Cancel', save: 'Save', close: 'Close',
  },
  es: {
    refine: 'Refinar cuadros con OpenCV',
    onnx: 'Modelo CPU (ONNX)', coreml: 'Modelo Apple (Core ML)',
    fieldSet: 'Definir el campo', fieldEdit: 'Editar el campo',
    fieldRemove: 'Eliminar límite del campo', fieldRemoveConfirm: '¿Eliminar de verdad?',
    fieldVideo: (video) => `Se aplica al vídeo «${video || 'sin nombre'}»`, fieldApplyAll: (count) => `Usar para los ${count} vídeos`, fieldPerVideo: 'Cada vídeo (cada posición de cámara) tiene su propio límite de campo.', fieldNudge: 'Este vídeo aún no tiene campo marcado. Márcalo para que el marcado automático solo considere a personas dentro del campo.', notNow: 'Ahora no',
    showFolder: 'Mostrar carpeta de entrenamiento',
    exportDataset: 'Exportar conjunto de datos',
    anonTrain: 'Imágenes de entrenamiento anonimizadas', anonTrainHint: 'Esta parte de las imágenes de entrenamiento se entrena con cabezas difuminadas, como en la exportación anonimizada, para que el modelo también reconozca personas en esas imágenes.', anonTrainOff: 'no',
    consistency: 'Comprobar coherencia', flagDetector: 'El segundo detector discrepa', flagVanished: 'Faltan jugadores de repente', flagVlm: 'VLM: revisar cuadros',
    importLabels: 'Importar etiquetas', importDataset: 'Importar conjunto de datos', importLabelsCandidates: 'Como sugerencias',
    importOnnx: 'Importar modelo ONNX',
    clearView: 'Ocultar jugadores', clearViewHint: 'Compone la imagen a partir de hasta 25 momentos del vídeo. Lo que se mueve desaparece, igual que los títulos. Desactívalo para ver la imagen original. Mejor desactivado si la cámara se mueve.', clearViewWait: 'Ocultando jugadores …',
    autoFind: 'Buscar automáticamente', autoFinding: 'Buscando …', autoDone: (n) => `Campo encontrado (${n} puntos). Revisa los bordes y arrastra puntos si hace falta.`, hideAreas: 'Ocultar zonas', hideDone: 'Listo', hideClear: 'Borrar zonas ocultas', hideHint: 'Arrastra rectángulos sobre lo que moleste (público, campo vecino, redes, banquillo). La búsqueda los ignora.', autoHint: 'Solo busca el borde del campo, sin líneas ni deporte. Después puedes ajustarlo a mano.',
    editorIntro: 'Haz clic en orden a lo largo del borde del campo. Si el campo sale de la imagen, coloca el punto en el borde de la imagen. Arrastra un punto para moverlo; doble clic para quitarlo.',
    zoomIn: 'Acercar', zoomOut: 'Alejar', zoomHint: 'También con Ctrl o ⌘ y la rueda del ratón. Desplázate para mover la imagen.', pointLabel: (index) => `Punto ${index}, las flechas lo mueven, Supr lo elimina`,
    pointPrompt: (index) => `Coloca el punto ${index} (al menos 4)`, crossing: 'Los bordes se cruzan: coloca los puntos en orden a lo largo del borde.',
    pointCount: (count) => "Puntos: {n}".replace('{n}', String(count)), removeLast: "Quitar el último punto", reset: 'Reiniciar', frameMissing: 'Falta el fotograma', cancel: 'Cancelar', save: 'Guardar', close: 'Cerrar',
  },
  fr: {
    refine: 'Affiner les boîtes avec OpenCV',
    onnx: 'Modèle CPU (ONNX)', coreml: 'Modèle Apple (Core ML)',
    fieldSet: 'Définir le terrain', fieldEdit: 'Modifier le terrain',
    fieldRemove: 'Supprimer la limite du terrain', fieldRemoveConfirm: 'Vraiment supprimer ?',
    fieldVideo: (video) => `S’applique à la vidéo « ${video || 'sans nom'} »`, fieldApplyAll: (count) => `Utiliser pour les ${count} vidéos`, fieldPerVideo: 'Chaque vidéo (chaque position de caméra) a sa propre limite de terrain.', fieldNudge: 'Aucun terrain n’est encore marqué pour cette vidéo. Marquez-le pour que le marquage automatique ne prenne en compte que les personnes sur le terrain.', notNow: 'Pas maintenant',
    showFolder: 'Afficher le dossier d’entraînement',
    exportDataset: 'Exporter le jeu de données',
    anonTrain: 'Images d’entraînement anonymisées', anonTrainHint: 'Cette part des images d’entraînement est entraînée avec des têtes floutées, comme dans l’export anonymisé, pour que le modèle reconnaisse aussi les personnes sur de telles images.', anonTrainOff: 'non',
    consistency: 'Vérifier la cohérence', flagDetector: 'Second détecteur en désaccord', flagVanished: 'Joueurs soudainement absents', flagVlm: 'VLM : vérifier les boîtes',
    importLabels: 'Importer des annotations', importDataset: 'Importer un jeu de données', importLabelsCandidates: 'Comme suggestions',
    importOnnx: 'Importer un modèle ONNX',
    clearView: 'Masquer les joueurs', clearViewHint: 'Compose l’image à partir de 25 moments de la vidéo au plus. Ce qui bouge disparaît, les titres aussi. Désactive pour voir l’image d’origine. À désactiver si la caméra bouge.', clearViewWait: 'Les joueurs sont masqués …',
    autoFind: 'Trouver automatiquement', autoFinding: 'Recherche …', autoDone: (n) => `Terrain trouvé (${n} points). Vérifiez les bords et déplacez des points si besoin.`, hideAreas: 'Masquer des zones', hideDone: 'Terminé', hideClear: 'Effacer les zones masquées', hideHint: 'Tracez des rectangles sur ce qui gêne (public, terrain voisin, filets, banc). La recherche les ignore.', autoHint: 'Ne cherche que le bord du terrain, sans lignes ni sport. Ajustez ensuite à la main.',
    editorIntro: 'Cliquez dans l’ordre le long du bord du terrain. Si le terrain sort de l’image, placez le point sur le bord de l’image. Faites glisser un point pour le déplacer, double-cliquez pour le supprimer.',
    zoomIn: 'Zoom avant', zoomOut: 'Zoom arrière', zoomHint: 'Aussi avec Ctrl ou ⌘ et la molette. Faites défiler pour déplacer l’image.', pointLabel: (index) => `Point ${index}, les flèches le déplacent, Suppr le supprime`,
    pointPrompt: (index) => `Placez le point ${index} (au moins 4)`, crossing: 'Les bords se croisent : placez les points dans l’ordre le long du bord.',
    pointCount: (count) => "Points : {n}".replace('{n}', String(count)), removeLast: "Supprimer le dernier point", reset: 'Réinitialiser', frameMissing: 'Image manquante', cancel: 'Annuler', save: 'Enregistrer', close: 'Fermer',
  },
};
