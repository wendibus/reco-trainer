import { useState } from 'react';
import { metricHelp, percent, type Result } from './BenchmarkPanel';
import ClassShape from './ClassShape';
import { hintText } from './hints';
import type { StepProps } from './StepsView';
import { categoryColor, type Language } from './useTrainer';

const text = {
  de: {
    title: 'Modelle vergleichen', intro: 'Alle Modelle bekommen dieselben Testbilder. So siehst du, welches bei neuen Spielen am besten ist.', back: 'Zurück zum Training',
    best: (name: string) => `„${name}“ schneidet am besten ab`, noTests: 'Zum Vergleichen fehlen Testbilder', noTestsHint: 'Nimm ein Video, das nicht zum Training gehört. Nur so zeigt der Vergleich, wie gut ein Modell bei neuen Spielen ist.', pickTests: 'Testvideos auswählen', moreTests: 'Weitere Testvideos',
    open: (n: number) => n === 1 ? '1 Testbild ist noch nicht geprüft' : `${n} Testbilder sind noch nicht geprüft`, openHint: 'Verglichen wird mit deinen geprüften Boxen. Schau die Testbilder deshalb zuerst durch.', check: 'Testbilder prüfen',
    noModel: 'Es gibt noch kein Modell für diese Sportart', noModelHint: 'Trainiere zuerst ein Modell oder importiere eins.', train: 'Zum Training', ready: 'Bereit zum Vergleichen', counts: (models: number, images: number) => `${models} ${models === 1 ? 'Modell' : 'Modelle'}, ${images} ${images === 1 ? 'Testbild' : 'Testbilder'}`,
    run: 'Vergleichen', again: 'Neu vergleichen', runHint: 'Alle Modelle auf den geprüften Testbildern laufen lassen.', stale: 'Seit diesem Vergleich haben sich die Testbilder geändert.', fresh: (n: number) => n === 1 ? '1 Modell ist noch nicht im Vergleich.' : `${n} Modelle sind noch nicht im Vergleich.`,
    points: (n: string) => `${n} von 100`, found: (a: number, b: number, wrong: number) => `${a} von ${b} gefunden, ${wrong} Fehlalarme`, speed: (ms: string) => `${ms} ms je Bild`, use: 'Verwenden', inUse: 'In Benutzung', failed: 'Test fehlgeschlagen',
    classes: 'Nach Klasse', classesHint: 'Höher ist besser. Gefundene, übersehene und falsche Boxen zählen mit. Der beste Wert ist hervorgehoben.', class: 'Klasse',
    combine: 'Die Stärken verbinden', combineHint: 'Ein kombiniertes Modell nimmt für jede Klasse das Modell, das sie am besten erkennt. Es rechnet dafür länger, weil mehrere Modelle laufen.', combineSame: 'Wähle mindestens zwei verschiedene Modelle.', name: 'Name', create: 'Kombiniertes Modell erstellen',
    counted: (n: number) => `Gezählt wird ab ${n} % Sicherheit. Je höher die Schwelle, desto weniger Fehlalarme, aber auch weniger Funde.`,
    sizes: (name: string) => `${name} nach Größe`, sizesHint: 'Ein Fund zählt, wenn die Mitte der Box höchstens eine Ballgröße von deiner Box entfernt ist. So zählt auch eine knapp verschobene Box bei einem kleinen Ball. Kleine Bälle sind am schwersten.', level: (n: number) => `ab ${n} %`, levelHint: (n: number) => `Nur Boxen ab ${n} % Sicherheit zählen.`, under: (n: number) => `unter ${n} px`, band: (a: number, b: number) => `${a}–${b} px`, over: (n: number) => `ab ${n} px`, foundAll: 'Gefunden', wrong: 'Fehlalarme',
    details: 'Alle Messwerte', model: 'Modell', threshold: 'Mindestsicherheit', thresholdHint: 'Boxen unter diesem Wert zählen im Vergleich nicht. Niedrig findet mehr, bringt aber mehr Fehlalarme.',
  },
  en: {
    title: 'Compare models', intro: 'Every model gets the same test images. This shows which one is best on new games.', back: 'Back to training',
    best: (name: string) => `“${name}” does best`, noTests: 'Test images are needed to compare', noTestsHint: 'Take a video that is not used for training. Only then does the comparison show how well a model does on new games.', pickTests: 'Choose test videos', moreTests: 'More test videos',
    open: (n: number) => n === 1 ? '1 test image has not been checked yet' : `${n} test images have not been checked yet`, openHint: 'Models are compared with the boxes you checked. So look through the test images first.', check: 'Check test images',
    noModel: 'There is no model for this sport yet', noModelHint: 'Train a model first, or import one.', train: 'Go to training', ready: 'Ready to compare', counts: (models: number, images: number) => `${models} ${models === 1 ? 'model' : 'models'}, ${images} test ${images === 1 ? 'image' : 'images'}`,
    run: 'Compare', again: 'Compare again', runHint: 'Run every model on the checked test images.', stale: 'The test images have changed since this comparison.', fresh: (n: number) => n === 1 ? '1 model is not in the comparison yet.' : `${n} models are not in the comparison yet.`,
    points: (n: string) => `${n} of 100`, found: (a: number, b: number, wrong: number) => `${a} of ${b} found, ${wrong} false alarms`, speed: (ms: string) => `${ms} ms per image`, use: 'Use', inUse: 'In use', failed: 'Test failed',
    classes: 'By class', classesHint: 'Higher is better. Found, missed and wrong boxes all count. The best value is highlighted.', class: 'Class',
    combine: 'Combine the strengths', combineHint: 'A combined model uses, for each class, the model that recognises it best. It takes longer because several models run.', combineSame: 'Choose at least two different models.', name: 'Name', create: 'Create combined model',
    counted: (n: number) => `Counted from ${n}% confidence. A higher threshold means fewer false alarms, but also fewer finds.`,
    sizes: (name: string) => `${name} by size`, sizesHint: 'A find counts when the centre of the box is at most one ball size away from your box. So a slightly shifted box on a small ball counts too. Small balls are the hardest.', level: (n: number) => `from ${n}%`, levelHint: (n: number) => `Only boxes from ${n}% confidence count.`, under: (n: number) => `under ${n} px`, band: (a: number, b: number) => `${a}–${b} px`, over: (n: number) => `${n} px and more`, foundAll: 'Found', wrong: 'False alarms',
    details: 'All measurements', model: 'Model', threshold: 'Minimum confidence', thresholdHint: 'Boxes below this value do not count in the comparison. A low value finds more but brings more false alarms.',
  },
  es: {
    title: 'Comparar modelos', intro: 'Todos los modelos reciben las mismas imágenes de prueba. Así ves cuál es mejor en partidos nuevos.', back: 'Volver al entrenamiento',
    best: (name: string) => `«${name}» es el mejor`, noTests: 'Faltan imágenes de prueba para comparar', noTestsHint: 'Usa un vídeo que no forme parte del entrenamiento. Solo así la comparación muestra cómo funciona un modelo en partidos nuevos.', pickTests: 'Elegir vídeos de prueba', moreTests: 'Más vídeos de prueba',
    open: (n: number) => n === 1 ? '1 imagen de prueba está sin revisar' : `${n} imágenes de prueba están sin revisar`, openHint: 'Los modelos se comparan con los cuadros que has revisado. Por eso, mira primero las imágenes de prueba.', check: 'Revisar imágenes de prueba',
    noModel: 'Aún no hay ningún modelo para este deporte', noModelHint: 'Entrena primero un modelo o importa uno.', train: 'Ir al entrenamiento', ready: 'Listo para comparar', counts: (models: number, images: number) => `${models} ${models === 1 ? 'modelo' : 'modelos'}, ${images} ${images === 1 ? 'imagen' : 'imágenes'} de prueba`,
    run: 'Comparar', again: 'Comparar de nuevo', runHint: 'Ejecutar todos los modelos con las imágenes de prueba revisadas.', stale: 'Las imágenes de prueba han cambiado desde esta comparación.', fresh: (n: number) => n === 1 ? '1 modelo aún no está en la comparación.' : `${n} modelos aún no están en la comparación.`,
    points: (n: string) => `${n} de 100`, found: (a: number, b: number, wrong: number) => `${a} de ${b} encontrados, ${wrong} falsas alarmas`, speed: (ms: string) => `${ms} ms por imagen`, use: 'Usar', inUse: 'En uso', failed: 'La prueba falló',
    classes: 'Por clase', classesHint: 'Más alto es mejor. Cuentan los cuadros encontrados, omitidos y erróneos. El mejor valor está resaltado.', class: 'Clase',
    combine: 'Unir los puntos fuertes', combineHint: 'Un modelo combinado usa para cada clase el modelo que mejor la reconoce. Tarda más porque se ejecutan varios modelos.', combineSame: 'Elige al menos dos modelos distintos.', name: 'Nombre', create: 'Crear modelo combinado',
    counted: (n: number) => `Se cuenta a partir de un ${n} % de confianza. Un umbral más alto da menos falsas alarmas, pero también menos aciertos.`,
    sizes: (name: string) => `${name} por tamaño`, sizesHint: 'Un hallazgo cuenta si el centro del cuadro está como mucho a un tamaño de balón de tu cuadro. Así también cuenta un cuadro algo desplazado en un balón pequeño. Los balones pequeños son los más difíciles.', level: (n: number) => `desde ${n} %`, levelHint: (n: number) => `Solo cuentan los cuadros desde un ${n} % de confianza.`, under: (n: number) => `menos de ${n} px`, band: (a: number, b: number) => `${a}–${b} px`, over: (n: number) => `${n} px o más`, foundAll: 'Encontrados', wrong: 'Falsas alarmas',
    details: 'Todas las mediciones', model: 'Modelo', threshold: 'Confianza mínima', thresholdHint: 'Los cuadros por debajo de este valor no cuentan. Un valor bajo encuentra más, pero con más falsas alarmas.',
  },
  fr: {
    title: 'Comparer les modèles', intro: 'Tous les modèles reçoivent les mêmes images de test. Tu vois ainsi lequel est le meilleur sur de nouveaux matchs.', back: 'Retour à l’entraînement',
    best: (name: string) => `« ${name} » est le meilleur`, noTests: 'Il manque des images de test pour comparer', noTestsHint: 'Prends une vidéo qui ne sert pas à l’entraînement. C’est la seule façon de voir ce que vaut un modèle sur de nouveaux matchs.', pickTests: 'Choisir des vidéos de test', moreTests: 'Autres vidéos de test',
    open: (n: number) => n === 1 ? '1 image de test n’est pas encore vérifiée' : `${n} images de test ne sont pas encore vérifiées`, openHint: 'Les modèles sont comparés à tes boîtes vérifiées. Parcours donc d’abord les images de test.', check: 'Vérifier les images de test',
    noModel: 'Il n’y a pas encore de modèle pour ce sport', noModelHint: 'Entraîne d’abord un modèle ou importes-en un.', train: 'Aller à l’entraînement', ready: 'Prêt à comparer', counts: (models: number, images: number) => `${models} ${models === 1 ? 'modèle' : 'modèles'}, ${images} ${images === 1 ? 'image' : 'images'} de test`,
    run: 'Comparer', again: 'Comparer à nouveau', runHint: 'Lancer tous les modèles sur les images de test vérifiées.', stale: 'Les images de test ont changé depuis cette comparaison.', fresh: (n: number) => n === 1 ? '1 modèle n’est pas encore dans la comparaison.' : `${n} modèles ne sont pas encore dans la comparaison.`,
    points: (n: string) => `${n} sur 100`, found: (a: number, b: number, wrong: number) => `${a} sur ${b} trouvés, ${wrong} fausses alertes`, speed: (ms: string) => `${ms} ms par image`, use: 'Utiliser', inUse: 'Utilisé', failed: 'Échec du test',
    classes: 'Par classe', classesHint: 'Plus c’est haut, mieux c’est. Les boîtes trouvées, manquées et fausses comptent. La meilleure valeur est mise en évidence.', class: 'Classe',
    combine: 'Réunir les points forts', combineHint: 'Un modèle combiné prend pour chaque classe le modèle qui la reconnaît le mieux. Il est plus lent, car plusieurs modèles tournent.', combineSame: 'Choisis au moins deux modèles différents.', name: 'Nom', create: 'Créer le modèle combiné',
    counted: (n: number) => `Compté à partir de ${n} % de confiance. Un seuil plus élevé donne moins de fausses alertes, mais aussi moins de trouvailles.`,
    sizes: (name: string) => `${name} par taille`, sizesHint: 'Une trouvaille compte si le centre de la boîte est au plus à une taille de ballon de ta boîte. Une boîte un peu décalée sur un petit ballon compte donc aussi. Les petits ballons sont les plus difficiles.', level: (n: number) => `dès ${n} %`, levelHint: (n: number) => `Seules les boîtes dès ${n} % de confiance comptent.`, under: (n: number) => `moins de ${n} px`, band: (a: number, b: number) => `${a}–${b} px`, over: (n: number) => `${n} px et plus`, foundAll: 'Trouvés', wrong: 'Fausses alertes',
    details: 'Toutes les mesures', model: 'Modèle', threshold: 'Confiance minimale', thresholdHint: 'Les boîtes sous cette valeur ne comptent pas. Une valeur basse trouve plus, avec plus de fausses alertes.',
  },
} satisfies Record<Language, unknown>;

/** Model comparison of the four-step interface: what is missing, one button, then the result. */
export default function CompareModels({ trainer, go }: StepProps) {
  const { categoryName, frames, independentCandidates, isWorking, language, post, setSelectedFrameID, setWorkspaceView, sport, startIndependentValidation, withFieldOffer, worker } = trainer;
  const s = text[language];
  const h = hintText[language];
  const [threshold, setThreshold] = useState(0.05);
  const [error, setError] = useState<string | null>(null);
  const [overrides, setOverrides] = useState<Record<string, string>>({});
  const [name, setName] = useState('');
  const [level, setLevel] = useState(0);

  const packages = worker?.modelLibrary?.packages ?? [];
  const models = packages.filter((model) => model.sport === (worker?.sport ?? sport));
  const tests = frames.filter((frame) => frame.heldOut && frame.reviewStatus !== 'candidate').length;
  const reference = worker?.benchmark?.groundTruth;
  const report = worker?.benchmark?.latest ?? null;
  const results = report?.results ?? [];
  const tested = results.filter((result) => result.status === 'completed');
  const stale = Boolean(report) && (report?.matchesGroundTruth === false || reference?.frameCount !== tests);
  const untested = report ? models.filter((model) => !results.some((result) => result.packageID === model.packageID)).length : 0;
  const nameOf = (id: string) => packages.find((model) => model.packageID === id)?.displayName || id;
  const winner = results.find((result) => result.rank === 1);
  // Ball or puck by size, for the models that have it (comparisons from before do not).
  const small = Object.keys(tested.find((result) => result.smallObjects)?.smallObjects ?? {}).map((category) => {
    const rows = tested.filter((result) => result.smallObjects?.[category]);
    const first = rows[0].smallObjects![category];
    const edges = first.sizeEdges;
    const bands = [s.under(edges[0]), ...edges.slice(1).map((edge, index) => s.band(edges[index], edge)), s.over(edges[edges.length - 1])];
    return { category, rows, first, bands, levels: first.levels.map((entry) => entry.threshold) };
  });

  async function act(work: () => Promise<unknown>) {
    setError(null);
    try { await work(); return true; }
    catch (failure) { setError(failure instanceof Error ? failure.message : String(failure)); return false; }
  }
  // The checked test images are the reference; taking them again when nothing changed gives the same one.
  const compare = () => act(async () => { await post('/api/benchmark-ground-truth'); await post('/api/benchmark', { threshold, language }); });

  const score = (result: Result, category: string) => result.metrics?.perClass?.[category]?.ap50;
  const bestFor = (category: string) => tested.reduce<Result | undefined>((best, result) => (score(result, category) ?? -1) > (best ? score(best, category) ?? -1 : -1) ? result : best, undefined)?.packageID;
  const chosen = (category: string) => overrides[category] ?? bestFor(category);
  const members = new Map<string, string[]>();
  for (const category of report?.classes ?? []) {
    const id = chosen(category);
    if (id) members.set(id, [...(members.get(id) ?? []), category]);
  }
  async function combine() {
    if (await act(() => post('/api/combine-models', { members: [...members].map(([packageID, categories]) => ({ packageID, categories })), name, language }))) { setName(''); setOverrides({}); }
  }

  const missing = independentCandidates.length ? { title: s.open(independentCandidates.length), hint: s.openHint, label: s.check, run: () => { setSelectedFrameID(independentCandidates[0].id); go(2); } }
    : !tests ? { title: s.noTests, hint: s.noTestsHint, label: s.pickTests, run: () => withFieldOffer(() => void startIndependentValidation()) }
    : !models.length ? { title: s.noModel, hint: s.noModelHint, label: s.train, run: () => go(3) } : null;

  return <>
    <div className="steps-scroll"><div className="steps-content">
      <div className="steps-title"><div><h2>{winner && !stale ? s.best(nameOf(winner.packageID)) : s.title}</h2><p>{s.intro}</p></div>
        <button data-hint={s.back} type="button" className="secondary-button" onClick={() => setWorkspaceView('training')}>{s.back}</button></div>
      {missing && <div className="steps-tip"><div><h3>{missing.title}</h3><p>{missing.hint}</p></div><button data-hint={missing.hint} type="button" onClick={missing.run} disabled={isWorking}>{missing.label}</button></div>}
      {error && <div className="benchmark-error" role="alert">{error}</div>}
      {report && (stale || untested > 0) && <p className="compare-note" role="status">{stale ? s.stale : s.fresh(untested)}</p>}
      {results.length > 0 && <ol className={stale ? 'compare-list stale' : 'compare-list'}>{results.map((result) => {
        const model = packages.find((entry) => entry.packageID === result.packageID);
        const numbers = result.metrics;
        return <li key={result.packageID} className={result.rank === 1 ? 'first' : ''}>
          <b className="compare-rank">{result.rank ?? '–'}</b>
          <div className="compare-name"><strong>{nameOf(result.packageID)}</strong><small>{numbers ? [s.found(numbers.truePositives, numbers.truePositives + numbers.falseNegatives, numbers.falsePositives), ...(result.meanLatencyMs == null ? [] : [s.speed(result.meanLatencyMs.toFixed(0))])].join(', ') : result.error || s.failed}</small></div>
          <div className="compare-score">{numbers && <><i><b style={{ width: `${numbers.qualityScore}%` }} /></i><span>{s.points(numbers.qualityScore.toFixed(0))}</span></>}</div>
          {model && (model.isActive ? <em>{s.inUse}</em> : numbers && <button data-hint={h.activate} type="button" className="secondary-button" disabled={isWorking} onClick={() => void act(() => post('/api/activate-model', { packageID: result.packageID, language }))}>{s.use}</button>)}
        </li>;
      })}</ol>}
      {report && tested.length > 0 && <p className="compare-counted">{s.counted(Math.round(report.threshold * 100))}</p>}
      {report && !stale && tested.length > 1 && report.classes.length > 1 && <>
        <section className="steps-panel"><h3>{s.classes}</h3><p>{s.classesHint}</p>
          <div className="ranking-scroll"><table className="compare-table"><thead><tr><th>{s.class}</th>{tested.map((result) => <th key={result.packageID}>{nameOf(result.packageID)}</th>)}</tr></thead>
            <tbody>{report.classes.map((category) => <tr key={category}><th scope="row"><ClassShape name={category} color={categoryColor(category)} />{categoryName(category)}</th>{tested.map((result) => <td key={result.packageID} className={bestFor(category) === result.packageID && (score(result, category) ?? 0) > 0 ? 'best' : ''}>{percent(score(result, category))}</td>)}</tr>)}</tbody></table></div>
        </section>
        <section className="steps-panel"><h3>{s.combine}</h3><p>{s.combineHint}</p>
          <form className="compare-combine" onSubmit={(event) => { event.preventDefault(); void combine(); }}>
            {report.classes.map((category) => <label key={category}><span><ClassShape name={category} color={categoryColor(category)} />{categoryName(category)}</span><select value={chosen(category) ?? ''} onChange={(event) => setOverrides((current) => ({ ...current, [category]: event.target.value }))}>{tested.map((result) => <option key={result.packageID} value={result.packageID}>{nameOf(result.packageID)}</option>)}</select></label>)}
            <label><span>{s.name}</span><input value={name} maxLength={80} onChange={(event) => setName(event.target.value)} /></label>
            <div className="steps-actions start"><button data-hint={h.combine} type="submit" className="secondary-button" disabled={isWorking || members.size < 2}>{s.create}</button>{members.size < 2 && <small>{s.combineSame}</small>}</div>
          </form>
        </section>
      </>}
      {report && !stale && small.map(({ category, rows, first, bands, levels }) => {
        const at = Math.min(level, levels.length - 1);
        return <section key={category} className="steps-panel"><h3>{s.sizes(categoryName(category))}</h3><p>{s.sizesHint}</p>
          {levels.length > 1 && <div className="segmented steps-tabs" role="group">{levels.map((value, index) => <button key={value} data-hint={s.levelHint(Math.round(value * 100))} type="button" className={index === at ? 'active' : ''} aria-pressed={index === at} onClick={() => setLevel(index)}>{s.level(Math.round(value * 100))}</button>)}</div>}
          <div className="ranking-scroll"><table className="compare-table"><thead><tr><th>{s.model}</th>{bands.map((band, index) => <th key={band}>{band} ({first.groundTruthBySize[index]})</th>)}<th>{s.foundAll} ({first.groundTruth})</th><th>{s.wrong}</th></tr></thead>
            <tbody>{rows.map((result) => { const entry = result.smallObjects![category].levels[at]; return <tr key={result.packageID}><th scope="row">{nameOf(result.packageID)}</th>{entry.foundBySize.map((count, index) => <td key={index}>{count}</td>)}<td>{entry.found}</td><td>{entry.falsePositives}</td></tr>; })}</tbody></table></div>
        </section>;
      })}
      <details className="steps-advanced"><summary>{s.details}</summary>
        <label className="steps-field">{s.threshold}<input type="range" min="0.01" max="0.5" step="0.01" value={threshold} onChange={(event) => setThreshold(Number(event.target.value))} /><span>{Math.round(threshold * 100)} %</span></label>
        <p>{s.thresholdHint}</p>
        {tested.length > 0 && <div className="ranking-scroll"><table className="compare-table"><thead><tr><th>{s.model}</th>{metricHelp[language].slice(1, 7).map(([label]) => <th key={label}>{label}</th>)}</tr></thead>
          <tbody>{tested.map((result) => <tr key={result.packageID}><th scope="row">{nameOf(result.packageID)}</th><td>{percent(result.metrics?.mAP50)}</td><td>{percent(result.metrics?.precision)}</td><td>{percent(result.metrics?.recall)}</td><td>{percent(result.metrics?.f1)}</td><td>{result.metrics ? `${result.metrics.falsePositives} / ${result.metrics.falseNegatives}` : '–'}</td><td>{result.meanLatencyMs == null ? '–' : `${result.meanLatencyMs.toFixed(0)} ms`}</td></tr>)}</tbody></table></div>}
        <dl className="compare-help">{metricHelp[language].slice(0, 7).map(([label, meaning]) => <div key={label}><dt>{label}</dt><dd>{meaning}</dd></div>)}</dl>
      </details>
    </div></div>
    <footer className="steps-bar"><p>{missing ? missing.title : `${s.ready}: ${s.counts(models.length, tests)}`}</p>
      {tests > 0 && !independentCandidates.length && <button data-hint={s.noTestsHint} type="button" className="secondary-button" disabled={isWorking} onClick={() => withFieldOffer(() => void startIndependentValidation())}>{s.moreTests}</button>}
      <button data-hint={s.runHint} type="button" className="primary-button" onClick={() => void compare()} disabled={isWorking || Boolean(missing)}>{report ? s.again : s.run}</button></footer>
  </>;
}
