import { useState } from 'react';
import { AdvancedOptions } from './AdvancedOptions';
import ClassShape from './ClassShape';
import ModelLibrary from './ModelLibrary';
import { hardCasesIntro, hardCasesTitle } from './HardCasesView';
import { recoExportText } from './RecoExportDialog';
import { stepText } from './stepText';
import type { StepProps } from './StepsView';
import { BatchReportPanel } from './TrainDialog';
import { categoryColor } from './useTrainer';

/** Step 4: train, see what the model finds, and look after the models. */
export default function StepTrain({ trainer, go }: StepProps) {
  const {
    activeModel, advanced, anonymizeFraction, api, categoryName, changeAdvanced, createPackage, folderName, framesReady, h, hardwareText, isWorking,
    language, runML, setAnonymizeFraction, chooseImport, setRecoExportOpen, setThreshold, setTrainDialogOpen, setWorkspaceView, stats, t, trainedModel, worker, x,
  } = trainer;
  const s = stepText[language];
  const [models, setModels] = useState(false);

  const measured = worker?.benchmark?.latest?.results.find((result) => result.packageID === activeModel?.packageID)?.metrics?.perClass;
  const rows = Object.entries(measured ?? {}).filter(([, value]) => value.groundTruth > 0).sort(([, a], [, b]) => b.recall - a.recall);
  const weakest = rows[rows.length - 1];
  const weak = weakest && weakest[1].recall < 0.5 ? categoryName(weakest[0]) : null;
  const tabs = <div className="segmented steps-tabs" role="group">
    <button data-hint={s.trainTab} type="button" className={models ? '' : 'active'} aria-pressed={!models} onClick={() => setModels(false)}>{s.trainTab}</button>
    <button data-hint={s.modelsTab} type="button" className={models ? 'active' : ''} aria-pressed={models} onClick={() => setModels(true)}>{s.modelsTab}</button>
  </div>;

  if (models) return <div className="steps-scroll"><div className="steps-content">{tabs}
    <div className="steps-actions start">
      <button data-hint={h.viewBenchmark} type="button" className="secondary-button" onClick={() => setWorkspaceView('benchmark')}>{s.compare}</button>
      <button data-hint={h.importModel} type="button" className="secondary-button" onClick={() => void runML('/api/import-model')} disabled={isWorking || !folderName}>{t.importModel}</button>
      <button data-hint={h.importOnnx} type="button" className="secondary-button" onClick={() => void chooseImport('onnx')} disabled={isWorking || !framesReady}>{x.importOnnx}</button>
      <button data-hint={recoExportText[language].buttonHint} type="button" className="secondary-button" onClick={() => setRecoExportOpen(true)} disabled={isWorking || !worker?.mlReady}>{recoExportText[language].button}</button>
      <button data-hint={h.onnx} type="button" className="secondary-button" onClick={() => void runML('/api/export-onnx')} disabled={isWorking || !trainedModel}>{x.onnx}</button>
      {(!worker?.platform || worker.platform === 'Darwin') && <button data-hint={h.coreml} type="button" className="secondary-button" onClick={() => void runML('/api/export-coreml')} disabled={isWorking || !trainedModel}>{x.coreml}</button>}
      <button data-hint={h.share} type="button" className="secondary-button" onClick={() => void createPackage()} disabled={isWorking || !trainedModel}>{s.share}</button>
    </div>
    <ModelLibrary trainer={trainer} />
  </div></div>;

  return <>
    <div className="steps-scroll"><div className="steps-content">{tabs}
      <div className="steps-title"><div><h2>{!trainedModel && !activeModel ? s.trainFirst : weak ? s.weak(weak) : rows.length ? s.good : s.notMeasured}</h2><p>{activeModel ? `${activeModel.displayName || activeModel.packageID}, ${hardwareText}` : hardwareText}</p></div>
        {activeModel && !rows.length && <button data-hint={h.viewBenchmark} type="button" className="secondary-button" onClick={() => setWorkspaceView('benchmark')}>{s.measure}</button>}
      </div>
      {rows.length > 0 && <ul className="steps-results">{rows.map(([name, value]) => <li key={name}><span><ClassShape name={name} color={categoryColor(name)} />{categoryName(name)}</span><i><b style={{ width: `${value.recall * 100}%`, background: categoryColor(name) }} /></i><span>{s.found(value.truePositives, value.groundTruth)}</span></li>)}</ul>}
      {weak && <div className="steps-tip"><div><h3>{s.tip(weak)}</h3><p>{s.tipHint}</p></div><button data-hint={s.addVideosHint} type="button" onClick={() => go(0)}>{s.addVideos}</button></div>}
      {trainedModel && <div className="steps-undo"><span>{hardCasesIntro(language)}</span><button data-hint={hardCasesIntro(language)} type="button" className="secondary-button" onClick={() => setWorkspaceView('hard-cases')}>{hardCasesTitle(language)}</button></div>}
      <BatchReportPanel language={language} api={api} busy={isWorking} onApply={setThreshold} />
      <AdvancedOptions language={language} tierInfo={worker?.hardwareTier} registry={worker?.modelRegistry ?? []} settings={advanced} onChange={changeAdvanced} />
      <label className="steps-field" data-hint={x.anonTrainHint}>{x.anonTrain}<select value={anonymizeFraction} onChange={(event) => setAnonymizeFraction(Number(event.target.value))} disabled={!worker?.mlReady}>{[0, 0.1, 0.25, 0.5].map((value) => <option key={value} value={value}>{value === 0 ? x.anonTrainOff : `${Math.round(value * 100)} %`}</option>)}</select></label>
    </div></div>
    <footer className="steps-bar"><p>{s.trainReady(stats.annotatedFrames)}</p><button data-hint={h.train} type="button" className="primary-button" onClick={() => setTrainDialogOpen(true)} disabled={isWorking || !stats.annotatedFrames}>{trainedModel ? s.trainNew : s.trainFirst}</button></footer>
  </>;
}
