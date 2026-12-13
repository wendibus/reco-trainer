import { useEffect, useState } from 'react';
import ClassShape from './ClassShape';
import type { MlLabelingInfo } from './MlLabelingDialog';
import { stepText } from './stepText';
import type { StepProps } from './StepsView';
import { categoryColor } from './useTrainer';

/** Step 2: one button. The classes are fixed per sport, the search terms come from the worker. */
export default function StepLabel({ trainer, go }: StepProps) {
  const {
    api, categories, categoryName, frames, framesReady, h, isWorking, language, openMlLabeling, post, runML, sport, startMlLabeling, useCuda, withFieldOffer, worker,
  } = trainer;
  const s = stepText[language];
  const [info, setInfo] = useState<MlLabelingInfo | null>(null);
  const [thorough, setThorough] = useState(true);
  const [license, setLicense] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!framesReady || isWorking) return;
    let active = true;
    post('/api/ml-labeling/info', { sport }).then((result) => { if (active) setInfo(result as unknown as MlLabelingInfo); }, (failure) => { if (active) setError(String(failure)); });
    return () => { active = false; };
  }, [framesReady, isWorking, frames.length, sport, language]);

  if (!framesReady) return <div className="steps-empty"><h2>{s.needImages}</h2><div className="steps-actions"><button data-hint={s.steps[0]} type="button" className="primary-button" onClick={() => go(0)}>{s.steps[0]}</button></div></div>;

  const open = frames.filter((frame) => !frame.annotations.length && !frame.emptyConfirmed).length;
  const samPossible = info?.tier !== 'weak';
  const sam = thorough && samPossible;
  const needsLicense = Boolean(sam && info && !info.licenseAccepted);
  const example = frames.find((frame) => frame.annotations.length) ?? frames[0];

  async function start() {
    if (!info) return;
    setError(null);
    try {
      await startMlLabeling({
        source: 'project', scope: open ? 'unlabelled' : 'all', methods: sam ? ['sam3', 'model'] : ['model'],
        quality: 'accurate', tileAll: true, thresholds: info.thresholds ?? {}, fullField: true, limits: info.squadLimits ?? {},
        vlmCheck: sam, vlmModel: info.vlmModels?.[0], licenseAccepted: info.licenseAccepted || license,
        categories: info.categories, prompts: info.prompts,
      });
    } catch (failure) { setError(failure instanceof Error ? failure.message : String(failure)); }
  }

  return <div className="steps-scroll"><div className="steps-content">
    <div className="steps-title"><div><h2>{open ? s.labelTitle(open) : s.labelDone}</h2><p>{s.labelIntro}</p></div></div>
    <div className="steps-label">
      <svg className="steps-picture" viewBox={`0 0 ${example.width} ${example.height}`} aria-hidden="true">
        <image href={`${api}/api/frame?id=${encodeURIComponent(example.id)}&s=${example.width}x${example.height}`} width={example.width} height={example.height} />
        {example.annotations.map((box) => <rect key={box.id} x={box.x} y={box.y} width={box.width} height={box.height} fill="none" stroke={categoryColor(box.category)} strokeWidth="2" vectorEffect="non-scaling-stroke" />)}
      </svg>
      <div className="steps-choices">
        <div><h3>{s.searched}</h3><ul className="steps-classes">{categories.map((name) => <li key={name}><ClassShape name={name} color={categoryColor(name)} />{categoryName(name)}</li>)}</ul></div>
        {info && !info.mlReady ? <><p>{s.needSetup}</p><button data-hint={h.setup} type="button" className="primary-button" onClick={() => void runML('/api/setup', { useCuda })} disabled={isWorking}>{s.setup}</button></> : <>
          <div className="steps-modes" role="group">
            <button data-hint={s.thoroughHint} type="button" aria-pressed={sam} disabled={!samPossible} onClick={() => setThorough(true)}><strong>{s.thorough}</strong><small>{samPossible ? s.thoroughHint : s.noSam}</small></button>
            <button data-hint={s.fastHint} type="button" aria-pressed={!sam} onClick={() => setThorough(false)}><strong>{s.fast}</strong><small>{s.fastHint}</small></button>
          </div>
          {info && !info.trainedClasses.length && <p>{s.noModel}</p>}
          {needsLicense && <label className="steps-license"><input type="checkbox" checked={license} onChange={(event) => setLicense(event.target.checked)} /><span>{s.license}. <a href={info?.licenseUrl} target="_blank" rel="noreferrer">{s.licenseLink}</a></span></label>}
          <button data-hint={s.labelIntro} type="button" className={open ? 'primary-button' : 'secondary-button'} onClick={() => withFieldOffer(() => void start())} disabled={!info || isWorking || (needsLicense && !license)}>{s.start}</button>
        </>}
        {!open && <button data-hint={s.toCheck} type="button" className="primary-button" onClick={() => go(2)}>{s.toCheck}</button>}
        {error && <div className="benchmark-error" role="alert">{error}</div>}
        <button data-hint={s.allOptions} type="button" className="steps-link" onClick={() => void openMlLabeling()} disabled={isWorking || !worker?.projectRoot}>{s.allOptions}</button>
      </div>
    </div>
  </div></div>;
}
