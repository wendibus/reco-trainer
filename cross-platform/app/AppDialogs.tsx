import AddVideosDialog from './AddVideosDialog';
import ImportClassesDialog from './ImportClassesDialog';
import { HintLayer } from './HintLayer';
import { CURRENT_VERSION, type Language, type Trainer } from './useTrainer';
import { HubDialog, HubShareDialog } from './ModelHub';
import { TrainDialog } from './TrainDialog';
import GpuDialogs from './GpuDialogs';
import { JobDialog, jobTitle } from './JobDialog';
import { ExportDialog, ExportResult } from './ExportDialog';
import { ConsistencyDialog, ConsistencyResult } from './ConsistencyDialog';
import RecoExportDialog from './RecoExportDialog';
import WhatsNew from './WhatsNew';
import MlLabelingDialog from './MlLabelingDialog';
import FieldOfferDialog from './FieldOfferDialog';
import FieldGeometryEditor from './FieldGeometryEditor';

/** Every dialog of the app and the hover hints. Shared by both interfaces. */
export default function AppDialogs({ trainer }: { trainer: Trainer }) {
  const {
    advanced, api, categories, categoryName, chooseLanguage, chooseMlLabelingVideos, closeWhatsNew, consistencyOpen,
    epochs, exportOpen, fieldEditorOpen, fieldFor, fieldFrame, fieldOffer, finishOnboarding, h, hintsEnabled,
    hubOpen, hubSharing, isWorking, labelRest, language, languagePromptOpen, mlLabeling, modelSize,
    onboardingChoiceOpen, importClasses, setImportClasses, post, recoExportOpen, refreshStatus, removeFieldGeometry, runML,
    saveFieldGeometry, setWorkspaceView, setConsistencyOpen, setExportOpen, setFieldEditorOpen, setFieldOffer, setFieldOfferSkipped,
    setHubOpen, setHubSharing, setMlLabeling, setOnboardingChoiceOpen, setRecoExportOpen,
    setSelectedFrameID, setTrainDialogOpen, setVideoWalkthroughOpen, setWalkthroughOpen, setWalkthroughStep,
    setWorker, startMlLabeling, startTraining, t, trainDialogOpen, trainFreshStart, unlabelledFrames, videoNames,
    videoWalkthroughOpen, walkthroughOpen, walkthroughStep, whatsNewOpen, worker, x,
  } = trainer;

  return <>
    <HintLayer enabled={hintsEnabled} />
    {languagePromptOpen && <div className="walkthrough-backdrop language-backdrop"><section className="language-dialog" role="dialog" aria-modal="true" aria-labelledby="language-title"><div className="language-globe" aria-hidden="true">文</div><h2 id="language-title">Sprache wählen · Choose your language</h2><p>Elige tu idioma · Choisissez votre langue</p><div className="language-choices">{([['de', 'Deutsch'], ['en', 'English'], ['es', 'Español'], ['fr', 'Français']] as [Language, string][]).map(([code, label]) => <button data-hint={h.language} type="button" key={code} onClick={() => chooseLanguage(code)}><strong>{label}</strong><span>{code.toUpperCase()} <b aria-hidden="true">→</b></span></button>)}</div><small>Videos and images always remain on this computer.</small></section></div>}
    {hubOpen && <HubDialog language={language} api={api} version={CURRENT_VERSION} current={modelSize} busy={isWorking} onClose={() => setHubOpen(false)} onInstall={(size, id, yoloLicenseAccepted) => { setHubOpen(false); void post('/api/hub-install', { size, id, language, ...(yoloLicenseAccepted ? { yoloLicenseAccepted } : {}) }); }} />}
    {hubSharing && <HubShareDialog language={language} yolo={String(hubSharing).includes('yolo-')} onCancel={() => setHubSharing(null)} onShare={(details) => { const packageID = hubSharing; setHubSharing(null); void post('/api/hub-share', { ...details, packageID, trainerVersion: CURRENT_VERSION, language }); }} />}
    {trainDialogOpen && <TrainDialog language={language} splits={worker?.splits} outside={unlabelledFrames.length} onLabelRest={labelRest} current={modelSize} epochs={epochs} freshStart={trainFreshStart} onCancel={() => setTrainDialogOpen(false)} onStart={startTraining} />}
    <GpuDialogs api={api} language={language} gpu={worker?.gpu} ready={!!worker?.projectRoot} busy={isWorking} operationName={(operation) => jobTitle(language, operation)} choose={(choice) => post('/api/gpu-choice', { choice }).then(() => refreshStatus.current?.()).catch((error) => setWorker((current) => current ? { ...current, error: String(error) } : current))} />
    <JobDialog api={api} language={language} fallback={worker?.jobs} cancel={(jobId) => post(`/api/jobs/${jobId}/cancel`)} cancelSimulation={(keep) => post('/api/simulation-cancel', { keep })} onJobEnded={() => refreshStatus.current?.()}
      renderResult={(job, close) => <><ExportResult job={job} language={language} onReveal={(exportName) => void post('/api/reveal-training-folder', { exportName }).catch(() => undefined)} /><ConsistencyResult job={job} language={language} onOpenFrame={(frameID) => { setSelectedFrameID(frameID); close(); }} /></>} />
    {consistencyOpen && <ConsistencyDialog language={language} tier={advanced.tier === 'auto' ? (worker?.hardwareTier?.detected ?? 'weak') : advanced.tier} registry={worker?.modelRegistry ?? []} onClose={() => setConsistencyOpen(false)} onStart={(options) => { setConsistencyOpen(false); void runML('/api/consistency-check', { ...options, tier: advanced.tier }); }} />}
    {exportOpen && <ExportDialog language={language} onClose={() => setExportOpen(false)} onShare={() => { setExportOpen(false); setWorkspaceView('share'); }} onStart={(options) => { setExportOpen(false); void runML('/api/export-dataset', options); }} />}
    {importClasses && <ImportClassesDialog info={importClasses} language={language} categoryName={categoryName} onCancel={() => setImportClasses(null)} onImport={(path, payload) => { setImportClasses(null); void runML(path, { ...payload, sport: trainer.sport }); }} />}
    {recoExportOpen && <RecoExportDialog language={language} packages={worker?.modelLibrary?.packages ?? []} categoryName={categoryName} onCancel={() => setRecoExportOpen(false)} onExport={(packageID, classes) => { setRecoExportOpen(false); void runML('/api/export-reco', { packageID, classes }); }} />}
    {whatsNewOpen && <WhatsNew language={language} version={CURRENT_VERSION} onClose={closeWhatsNew} />}
    {trainer.addingVideos && <AddVideosDialog key={trainer.addingVideos.videos.map((video) => video.name).join('|')} info={trainer.addingVideos} language={language} api={api} framesPerVideo={trainer.framesPerVideo} onFolder={() => void trainer.chooseNewVideos(trainer.addingVideos!.pick)} onCancel={() => trainer.setAddingVideos(null)} onAdd={(videos, count) => void trainer.addVideos(videos, count)} />}
    {mlLabeling && <MlLabelingDialog key={mlLabeling.folder} language={language} api={api} info={mlLabeling} categoryName={categoryName} onChooseFolder={chooseMlLabelingVideos} onCancel={() => setMlLabeling(null)} onStart={startMlLabeling} />}
    {fieldOffer && <FieldOfferDialog language={language} onCancel={() => setFieldOffer(null)} onSetField={() => { setFieldOffer(null); setFieldEditorOpen(true); }} onContinue={() => { const start = fieldOffer; setFieldOffer(null); setFieldOfferSkipped(true); start(); }} />}
    {fieldEditorOpen && fieldFrame && <FieldGeometryEditor key={fieldFrame.videoName} language={language} api={api} frame={fieldFrame} existing={fieldFor(fieldFrame.videoName)} videoCount={videoNames.length} onSave={saveFieldGeometry} onRemove={removeFieldGeometry} onCancel={() => setFieldEditorOpen(false)} />}
    {onboardingChoiceOpen && !languagePromptOpen && <div className="walkthrough-backdrop" role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget) finishOnboarding(); }}><section className="onboarding-choice-dialog" role="dialog" aria-modal="true" aria-labelledby="onboarding-choice-title"><button data-hint={h.close} type="button" className="walkthrough-close" aria-label={t.close} onClick={finishOnboarding}>×</button><h2 id="onboarding-choice-title">{t.onboardingChoiceTitle}</h2><p>{t.onboardingChoiceSubtitle}</p><div className="onboarding-choice-options"><button data-hint={h.watchVideo} type="button" onClick={() => { setOnboardingChoiceOpen(false); setVideoWalkthroughOpen(true); }}><strong>▶ {t.onboardingWatchVideo}</strong><span>{t.onboardingWatchVideoHint}</span></button><button data-hint={h.steps} type="button" onClick={() => { setOnboardingChoiceOpen(false); setWalkthroughStep(0); setWalkthroughOpen(true); }}><strong>☰ {t.onboardingSteps}</strong><span>{t.onboardingStepsHint}</span></button></div><small>Videos and images always remain on this computer.</small></section></div>}
    {videoWalkthroughOpen && <div className="walkthrough-backdrop" role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget) finishOnboarding(); }}><section className="video-walkthrough-dialog" role="dialog" aria-modal="true" aria-labelledby="video-walkthrough-title"><div className="video-walkthrough-header"><h2 id="video-walkthrough-title">{t.videoWalkthroughTitle}</h2><button data-hint={h.close} type="button" className="primary-button" onClick={finishOnboarding}>{t.done}</button></div><video src={`/walkthrough-${language}.mp4`} controls autoPlay playsInline /></section></div>}
    {walkthroughOpen && !languagePromptOpen && <div className="walkthrough-backdrop" role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget) finishOnboarding(); }}><section className="walkthrough-dialog" role="dialog" aria-modal="true" aria-labelledby="walkthrough-title"><button data-hint={h.close} type="button" className="walkthrough-close" aria-label={t.close} onClick={finishOnboarding}>×</button><div className="walkthrough-kicker">{t.step} {walkthroughStep + 1} / {t.walkthrough.length}</div><h2 id="walkthrough-title">{t.walkthroughTitle}</h2><div className="walkthrough-progress" aria-hidden="true">{t.walkthrough.map((_, index) => <span key={index} className={index <= walkthroughStep ? 'active' : ''} />)}</div><article><div className="walkthrough-number">{walkthroughStep + 1}</div><div><h3>{t.walkthrough[walkthroughStep][0]}</h3><p>{t.walkthrough[walkthroughStep][1]}</p></div></article><footer><button data-hint={h.back} type="button" className="secondary-button" onClick={() => setWalkthroughStep((value) => Math.max(0, value - 1))} disabled={walkthroughStep === 0}>{t.back}</button><button data-hint={walkthroughStep < t.walkthrough.length - 1 ? h.forward : h.close} type="button" className="primary-button walkthrough-next" onClick={() => { if (walkthroughStep < t.walkthrough.length - 1) setWalkthroughStep((value) => value + 1); else finishOnboarding(); }}><span>{walkthroughStep < t.walkthrough.length - 1 ? t.next : t.done}</span><b className="forward-arrow" aria-hidden="true">{walkthroughStep < t.walkthrough.length - 1 ? '→' : '✓'}</b></button></footer></section></div>}
  </>;
}
