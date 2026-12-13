import { AugmentationStudio } from './AugmentationStudio';
import BenchmarkPanel from './BenchmarkPanel';
import BallTrackingPlayer from './BallTrackingPlayer';
import { type Trainer } from './useTrainer';

/** The views beside labeling and training: augmentation, benchmark and ball tracking. */
export default function ToolView({ trainer }: { trainer: Trainer }) {
  const {
    api, isWorking, language, modelSize, post, sport, sportName, stats, worker, workspaceView, x,
  } = trainer;

  if (workspaceView === 'augment') return <AugmentationStudio language={language} api={api} busy={isWorking} modelSize={modelSize} post={post} projectKey={`${worker?.projectRoot ?? ''}|${worker?.mlReady ? 1 : 0}`} />;
  if (workspaceView === 'benchmark') return <BenchmarkPanel language={language} busy={isWorking} operation={worker?.operation} progress={worker?.progress ?? 0} message={worker?.message} error={worker?.error} log={worker?.log} frameCount={stats.frameCount} automaticCount={stats.automaticCount} sport={worker?.sport ?? sport} sportLabel={sportName} models={worker?.modelLibrary?.packages ?? []} benchmark={worker?.benchmark} post={post} />;
  if (workspaceView === 'simulation') return <BallTrackingPlayer language={language} api={api} busy={isWorking} operation={worker?.operation} progress={worker?.progress ?? 0} message={worker?.message} error={worker?.error} stage={worker?.stage} simulation={worker?.simulation} simulationB={worker?.simulationB} models={worker?.modelLibrary?.packages ?? []} modelSize={modelSize} sport={worker?.sport ?? sport} projectKey={worker?.projectRoot ?? ''} post={post} />;
  return null;
}
