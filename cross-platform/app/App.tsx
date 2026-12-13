import { useState } from 'react';
import ClassicView from './ClassicView';
import StepsView from './StepsView';
import { useTrainer } from './useTrainer';

const INTERFACE_KEY = 'reco-interface-v1';

/** While the four-step interface grows, both can be used on the same project. */
export default function App() {
  const trainer = useTrainer();
  const [steps, setSteps] = useState(() => {
    try { return window.localStorage.getItem(INTERFACE_KEY) === 'steps'; } catch { return false; }
  });
  function choose(next: boolean) {
    setSteps(next);
    trainer.setWorkspaceView('training');
    try { window.localStorage.setItem(INTERFACE_KEY, next ? 'steps' : 'classic'); } catch { /* optional preference */ }
  }
  return steps ? <StepsView trainer={trainer} onClassic={() => choose(false)} /> : <ClassicView trainer={trainer} onSteps={() => choose(true)} />;
}
