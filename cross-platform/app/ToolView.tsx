import { useState } from 'react';
import { AugmentationStudio } from './AugmentationStudio';
import BenchmarkPanel from './BenchmarkPanel';
import BallTrackingPlayer, { type BallTrackingProps } from './BallTrackingPlayer';
import ShareView from './ShareView';
import RecoView, { recoViewTitle, singleVideoText } from './RecoView';
import './steps.css';
import { type Trainer } from './useTrainer';

export function trackingProps({ api, isWorking, language, modelSize, post, sport, worker }: Trainer): BallTrackingProps {
  return {
    language, api, busy: isWorking, operation: worker?.operation, progress: worker?.progress ?? 0, message: worker?.message, error: worker?.error, stage: worker?.stage,
    simulation: worker?.simulation, simulationB: worker?.simulationB, models: worker?.modelLibrary?.packages ?? [], modelSize, sport: worker?.sport ?? sport, projectKey: worker?.projectRoot ?? '', post,
  };
}

/** The views beside labeling and training: augmentation, benchmark and ball tracking. */
export default function ToolView({ trainer }: { trainer: Trainer }) {
  const {
    api, isWorking, language, modelSize, post, sport, sportName, stats, worker, workspaceView, x,
  } = trainer;

  if (workspaceView === 'augment') return <AugmentationStudio language={language} api={api} busy={isWorking} modelSize={modelSize} post={post} projectKey={`${worker?.projectRoot ?? ''}|${worker?.mlReady ? 1 : 0}`} />;
  if (workspaceView === 'benchmark') return <BenchmarkPanel language={language} busy={isWorking} operation={worker?.operation} progress={worker?.progress ?? 0} message={worker?.message} error={worker?.error} log={worker?.log} frameCount={stats.frameCount} automaticCount={stats.automaticCount} sport={worker?.sport ?? sport} sportLabel={sportName} models={worker?.modelLibrary?.packages ?? []} benchmark={worker?.benchmark} post={post} />;
  if (workspaceView === 'simulation') return <Tracking trainer={trainer} />;
  if (workspaceView === 'share') return <div className="reco-classic"><div className="steps-page embedded"><ShareView key={worker?.projectRoot} trainer={trainer} /></div></div>;
  return null;
}

/** Ball tracking in the old interface: as Reco does it, or the earlier simulation on one video. */
function Tracking({ trainer }: { trainer: Trainer }) {
  const [single, setSingle] = useState(false);
  const { title, hint, recoHint } = singleVideoText[trainer.language];
  return <div className="reco-classic">
    <div className="segmented" role="group">
      <button data-hint={recoHint} type="button" className={single ? '' : 'active'} aria-pressed={!single} onClick={() => setSingle(false)}>{recoViewTitle(trainer.language)}</button>
      <button data-hint={hint} type="button" className={single ? 'active' : ''} aria-pressed={single} onClick={() => setSingle(true)}>{title}</button>
    </div>
    {single ? <BallTrackingPlayer {...trackingProps(trainer)} /> : <div className="steps-page embedded"><RecoView key={trainer.worker?.projectRoot} {...trackingProps(trainer)} /></div>}
  </div>;
}
