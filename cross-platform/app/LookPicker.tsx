import { useLayoutEffect, useState } from 'react';
import type { Language } from './useTrainer';
import './looks.css';

const LOOK_KEY = 'reco-look-v1';
const LOOKS = [['modern', 'Modern'], ['peaches', 'Peaches'], ['doors', 'Doors'], ['pinguin', 'Pinguin']] as const;
export type Look = (typeof LOOKS)[number][0];

const TEXT: Record<Language, { title: string; hints: Record<Look, string> }> = {
  de: { title: 'Aussehen', hints: { modern: 'Klare Formen und Grundfarben.', peaches: 'Rund und hell, ähnlich wie auf dem Mac.', doors: 'Flach und kantig, ähnlich wie unter Windows.', pinguin: 'Dunkle Kopfleiste und Orange, ähnlich wie unter Linux.' } },
  en: { title: 'Look', hints: { modern: 'Clear shapes and primary colours.', peaches: 'Round and light, similar to a Mac.', doors: 'Flat and crisp, similar to Windows.', pinguin: 'Dark header and orange, similar to Linux.' } },
  es: { title: 'Aspecto', hints: { modern: 'Formas claras y colores primarios.', peaches: 'Redondo y claro, parecido a un Mac.', doors: 'Plano y nítido, parecido a Windows.', pinguin: 'Cabecera oscura y naranja, parecido a Linux.' } },
  fr: { title: 'Apparence', hints: { modern: 'Formes claires et couleurs primaires.', peaches: 'Rond et clair, proche du Mac.', doors: 'Plat et net, proche de Windows.', pinguin: 'En-tête sombre et orange, proche de Linux.' } },
};

/** The look of the four-step interface, kept in the browser. Only this interface sets it; the old one stays as it is. */
export function useLook(): [Look, (next: Look) => void] {
  const [look, setLook] = useState<Look>(() => {
    try { const saved = window.localStorage.getItem(LOOK_KEY); return LOOKS.find(([id]) => id === saved)?.[0] ?? 'modern'; } catch { return 'modern'; }
  });
  useLayoutEffect(() => {
    document.documentElement.dataset.look = look;
    return () => { delete document.documentElement.dataset.look; };
  }, [look]);
  return [look, (next) => {
    setLook(next);
    try { window.localStorage.setItem(LOOK_KEY, next); } catch { /* optional preference */ }
  }];
}

export default function LookPicker({ language, look, onChoose }: { language: Language; look: Look; onChoose: (next: Look) => void }) {
  const text = TEXT[language];
  return <div className="look-picker" role="group" aria-label={text.title}><span>{text.title}</span>
    <div>{LOOKS.map(([id, name]) => <button key={id} data-hint={text.hints[id]} type="button" aria-pressed={look === id} onClick={() => onChoose(id)}>
      <i className={`look-sample ${id}`} aria-hidden="true"><i /><i /><i /></i>{name}</button>)}</div>
  </div>;
}
