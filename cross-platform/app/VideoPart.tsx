import { useState } from 'react';
import type { Language } from './useTrainer';

/** The stretch of the video to take images from, in seconds. */
export type Part = { from?: number; to?: number };

const text = {
  de: { label: 'Teil des Videos', whole: 'Ganzes Video', range: 'Von … bis …', from: 'Von', to: 'Bis', end: 'Ende', wrong: 'Bitte Zeiten als Minuten (5) oder Minuten:Sekunden (8:30) angeben, „Bis“ nach „Von“.' },
  en: { label: 'Part of the video', whole: 'Whole video', range: 'From … to …', from: 'From', to: 'To', end: 'end', wrong: 'Give times as minutes (5) or minutes:seconds (8:30), with “To” after “From”.' },
  es: { label: 'Parte del vídeo', whole: 'Todo el vídeo', range: 'De … a …', from: 'De', to: 'A', end: 'final', wrong: 'Indica los tiempos en minutos (5) o minutos:segundos (8:30), con «A» después de «De».' },
  fr: { label: 'Partie de la vidéo', whole: 'Toute la vidéo', range: 'De … à …', from: 'De', to: 'À', end: 'fin', wrong: 'Indique les temps en minutes (5) ou minutes:secondes (8:30), « À » après « De ».' },
} satisfies Record<Language, unknown>;

/** "5" or "8:30" as seconds; null for anything else. */
function seconds(value: string) {
  const found = /^(\d+)(?::([0-5]?\d))?$/.exec(value.trim());
  return found ? Number(found[1]) * 60 + Number(found[2] ?? 0) : null;
}

/** The choice and what it means: undefined for the whole video, null while the times make no sense. */
export function useVideoPart() {
  const [mode, setMode] = useState<'whole' | 'range'>('whole');
  const [from, setFrom] = useState('');
  const [to, setTo] = useState('');
  let part: Part | null | undefined;
  if (mode === 'range') {
    const start = from.trim() ? seconds(from) : 0;
    const end = to.trim() ? seconds(to) : undefined;
    part = start === null || end === null || (end !== undefined && end <= start) ? null : { from: start, to: end };
  }
  return { mode, setMode, from, setFrom, to, setTo, part };
}

export default function VideoPart({ state, language }: { state: ReturnType<typeof useVideoPart>; language: Language }) {
  const s = text[language];
  const { mode, setMode, from, setFrom, to, setTo, part } = state;
  return <div className="video-part">
    <label>{s.label}<select value={mode} onChange={(event) => setMode(event.target.value as typeof mode)}>
      <option value="whole">{s.whole}</option><option value="range">{s.range}</option>
    </select></label>
    {mode === 'range' && <><label>{s.from}<input placeholder="0:00" value={from} onChange={(event) => setFrom(event.target.value)} /></label><label>{s.to}<input placeholder={s.end} value={to} onChange={(event) => setTo(event.target.value)} /></label></>}
    {part === null && <small role="alert">{s.wrong}</small>}
  </div>;
}
