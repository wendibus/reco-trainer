import { RELEASE_CHANNEL, channelText } from './updateChannel';
import ProjectMenu, { NewProjectDialog, sportOptions } from './ProjectMenu';
import { useEffect, useRef, useState } from 'react';
import AppDialogs from './AppDialogs';
import { LogCopyButton } from './LogCopy';
import StepCheck, { isUnsure } from './StepCheck';
import StepLabel from './StepLabel';
import StepTrain from './StepTrain';
import StepVideos from './StepVideos';
import { stepText } from './stepText';
import ToolView, { trackingProps } from './ToolView';
import CompareModels from './CompareModels';
import ShareView from './ShareView';
import HardCasesView, { hardCasesIntro, hardCasesTitle } from './HardCasesView';
import RecoView, { recoViewTitle } from './RecoView';
import { gpuText } from './GpuDialogs';
import type { Language, Sport, Trainer } from './useTrainer';
import './steps.css';
import LookPicker, { useLook } from './LookPicker';

export type StepProps = { trainer: Trainer; go: (step: number) => void; onNewProject?: () => void; };

const LANGUAGES: [Language, string][] = [['de', 'Deutsch'], ['en', 'English'], ['es', 'Español'], ['fr', 'Français']];

/** The interface in four steps: videos, label, check, train. */
export default function StepsView({ trainer, onClassic }: { trainer: Trainer; onClassic: () => void }) {
  const {
    api, availableUpdate, betaUpdates, toggleBetaUpdates, inLauncher, channelNote, setChannelNote, chooseLanguage, dismissUpdate, dismissedUpdateVersion, frames, h, hintsEnabled, isWorking, language, runML,
    setCategory, setConsistencyOpen, setEditorKeys, setExportOpen, setOnboardingChoiceOpen, setSport, setWhatsNewOpen, setWorkspaceView,
    sport, t, toggleHints, trainedModel, useCuda, worker, workerOnline, workspaceView, x, framesReady, advanced, revealTrainingFolder, videoNames, fieldFor,
  } = trainer;
  const s = stepText[language];
  const [step, setStep] = useState(0);
  const [menu, setMenu] = useState<'tools' | 'settings' | null>(null);
  const [newProject, setNewProject] = useState(false);
  const [look, setLook] = useLook();
  const askedForLast = useRef(false);
  const menuRef = useRef<HTMLDivElement>(null);
  const labelled = frames.length > 0 && frames.every((frame) => frame.annotations.length || frame.emptyConfirmed);
  const finished = [framesReady && videoNames.every((name) => fieldFor(name)), labelled, labelled && !frames.some((frame) => frame.annotations.some(isUnsure)), trainedModel];

  function go(next: number) {
    setWorkspaceView('training');
    setStep(next);
    setMenu(null);
  }
  function tool(action: () => void) { setMenu(null); action(); }

  // Go on where the last session ended, instead of asking for a folder every time.
  useEffect(() => {
    if (!workerOnline || !worker || worker.selectedFolder || askedForLast.current) return;
    askedForLast.current = true;
    void trainer.openProject({ last: true });
  }, [workerOnline, worker?.selectedFolder]);
  // Another project starts at the first step.
  useEffect(() => { setStep(0); setWorkspaceView('training'); }, [worker?.selectedFolder]);

  // Shortcuts of the picture editor: StepCheck switches them on where a picture is edited.
  useEffect(() => { setEditorKeys(false); return () => setEditorKeys(true); }, []);
  useEffect(() => {
    if (!menu) return;
    const outside = (event: PointerEvent) => { if (!menuRef.current?.contains(event.target as Node)) setMenu(null); };
    const escape = (event: KeyboardEvent) => { if (event.key === 'Escape') setMenu(null); };
    window.addEventListener('pointerdown', outside);
    window.addEventListener('keydown', escape);
    return () => { window.removeEventListener('pointerdown', outside); window.removeEventListener('keydown', escape); };
  }, [menu]);

  const Step = [StepVideos, StepLabel, StepCheck, StepTrain][step];
  const sideView = workspaceView !== 'training';

  return <main className="steps-page app-window"><AppDialogs trainer={trainer} />
    {newProject && <NewProjectDialog trainer={trainer} onClose={() => setNewProject(false)} />}
    <header className="steps-header">
      <div className="steps-brand"><svg width="50" height="20" viewBox="0 0 54 22" aria-hidden="true"><circle cx="9" cy="12" r="8" fill="#d9301c" /><path d="M20 4h16v16H20z" fill="#1d4fc4" /><path d="M46 3l8 17H38z" fill="#f4b90a" /></svg><h1>Reco Trainer</h1>{RELEASE_CHANNEL === 'beta' && <span className="beta-badge" data-hint={channelText[language].badge}>{channelText[language].beta}</span>}<ProjectMenu trainer={trainer} onNew={() => setNewProject(true)} /></div>
      <nav className="steps-nav" aria-label={s.stepsLabel}>{s.steps.map((name, index) => <button key={name} data-hint={s.stepHints[index]} type="button" aria-current={!sideView && step === index ? 'step' : undefined} className={finished[index] ? 'finished' : ''} onClick={() => go(index)}><b aria-hidden="true">{finished[index] ? '✓' : index + 1}</b>{name}</button>)}</nav>
      <div className="steps-menus" ref={menuRef}>
        <button data-hint={s.tools} type="button" aria-expanded={menu === 'tools'} onClick={() => setMenu(menu === 'tools' ? null : 'tools')}>{s.tools}</button>
        <button data-hint={s.settings} type="button" aria-expanded={menu === 'settings'} onClick={() => setMenu(menu === 'settings' ? null : 'settings')}><svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.2" aria-hidden="true"><circle cx="8" cy="8" r="7" /><ellipse cx="8" cy="8" rx="3" ry="7" /><path d="M1 8h14" /></svg>{s.settings}</button>
        {menu === 'tools' && <div className="steps-menu">
          <button data-hint={h.viewSimulation} type="button" onClick={() => tool(() => setWorkspaceView('simulation'))}>{recoViewTitle(language)}</button>
          <button data-hint={hardCasesIntro(language)} type="button" onClick={() => tool(() => setWorkspaceView('hard-cases'))}>{hardCasesTitle(language)}</button>
          <button data-hint={h.viewAugment} type="button" onClick={() => tool(() => setWorkspaceView('augment'))}>Augmentation Studio</button>
          <hr />
          <button data-hint={h.consistency} type="button" disabled={isWorking || !framesReady || !worker?.mlReady} onClick={() => tool(() => setConsistencyOpen(true))}>{x.consistency}</button>
          <button data-hint={h.refine} type="button" disabled={isWorking || !framesReady} onClick={() => tool(() => void runML('/api/refine-boxes', { tier: advanced.tier, refineMethod: advanced.refineMethod }))}>{x.refine}</button>
          <button data-hint={h.exportDataset} type="button" disabled={!framesReady} onClick={() => tool(() => setExportOpen(true))}>{x.exportDataset}</button>
          {worker?.projectRoot && <button data-hint={h.showFolder} type="button" onClick={() => tool(() => void revealTrainingFolder())}>{x.showFolder}</button>}
          {worker?.log && <div className="steps-menu-row"><LogCopyButton language={language} api={api} /></div>}
        </div>}
        {menu === 'settings' && <div className="steps-menu">
          <LookPicker language={language} look={look} onChoose={setLook} />
          <hr />
          <label className="steps-menu-row">{s.language}<select value={language} onChange={(event) => { chooseLanguage(event.target.value as Language); setOnboardingChoiceOpen(false); }}>{LANGUAGES.map(([code, label]) => <option key={code} value={code}>{label}</option>)}</select></label>
          <label className="steps-menu-row">{t.sport}<select value={sport} disabled={isWorking} onChange={(event) => { const next = event.target.value as Sport; setSport(next); setCategory(next === 'hockey' ? 'puck' : 'ball'); }}>{sportOptions(t).map(([key, label]) => <option key={key} value={key}>{label}</option>)}</select></label>
          <label className="steps-menu-row">{s.hints}<select value={hintsEnabled ? 'on' : 'off'} onChange={toggleHints}><option value="on">{s.on}</option><option value="off">{s.off}</option></select></label>
          {!inLauncher && <label className="steps-menu-row" data-hint={betaUpdates ? channelText[language].on : channelText[language].off}>🧪 {channelText[language].beta}<input type="checkbox" checked={betaUpdates} onChange={toggleBetaUpdates} /></label>}
          <hr />
          <button data-hint={h.setup} type="button" disabled={isWorking} onClick={() => tool(() => void runML('/api/setup', { useCuda }))}>{t.setup}</button>
          {worker?.gpu?.offer && <button data-hint={h.gpuTest} type="button" disabled={isWorking} onClick={() => tool(() => void runML('/api/gpu-choice', { choice: 'yes' }))}>{gpuText[language].test}</button>}
          <button data-hint={h.help} type="button" onClick={() => tool(() => setOnboardingChoiceOpen(true))}>{t.help}</button>
          <button data-hint={h.whatsNew} type="button" onClick={() => tool(() => setWhatsNewOpen(true))}>{s.news}</button>
          <hr />
          <button data-hint={s.backToOldHint} type="button" onClick={() => { if (workspaceView === 'hard-cases') setWorkspaceView('training'); onClassic(); }}>{s.backToOld}</button>
        </div>}
      </div>
    </header>
    {channelNote && <div className="update-banner"><span>🧪 {channelNote.kind === 'off' ? channelText[language].offNote : channelText[language].backToStable(channelNote.version)}</span><button data-hint={h.dismiss} type="button" className="update-banner-dismiss" onClick={() => setChannelNote(null)}>{t.close}</button></div>}
    {availableUpdate && availableUpdate.version !== dismissedUpdateVersion && <div className="update-banner"><span>{availableUpdate.beta ? channelText[language].available(availableUpdate.version) : t.updateAvailable(availableUpdate.version)}</span><a href={availableUpdate.url} target="_blank" rel="noreferrer" className="update-banner-download">{t.updateDownload}</a><button data-hint={h.dismiss} type="button" className="update-banner-dismiss" onClick={() => dismissUpdate(availableUpdate.version)}>{t.updateDismiss}</button></div>}
    {(!workerOnline || worker?.error) && <div className="steps-error" role="alert">{workerOnline ? worker?.error : t.offline}</div>}
    <div className="steps-main">{workspaceView === 'benchmark' ? <CompareModels trainer={trainer} go={go} />
      : workspaceView === 'simulation' ? <RecoView key={worker?.projectRoot} {...trackingProps(trainer)} onHardCases={() => setWorkspaceView('hard-cases')} />
      : workspaceView === 'share' ? <ShareView key={worker?.projectRoot} trainer={trainer} />
      : workspaceView === 'hard-cases' ? <HardCasesView key={worker?.projectRoot} trainer={trainer} go={go} />
      : sideView ? <div className="steps-tool"><ToolView trainer={trainer} /></div> : <Step trainer={trainer} go={go} onNewProject={() => setNewProject(true)} />}</div>
  </main>;
}
