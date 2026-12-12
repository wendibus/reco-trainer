import { useState } from 'react';

type Language = 'de' | 'en' | 'es' | 'fr';

const TEXT: Record<Language, { copy: string; hint: string; copied: string; saved: string; failed: string }> = {
  de: { copy: 'Logfile kopieren', hint: 'Kopiert das vollständige Protokoll seit dem Start der App, mit Versionen und Fehlern. Persönliche Ordnerpfade werden ersetzt.', copied: 'Kopiert', saved: 'Als Datei gespeichert', failed: 'Nicht möglich' },
  en: { copy: 'Copy log file', hint: 'Copies the complete log since the app was started, with versions and errors. Personal folder paths are replaced.', copied: 'Copied', saved: 'Saved as a file', failed: 'Not possible' },
  es: { copy: 'Copiar registro', hint: 'Copia el registro completo desde que se inició la app, con versiones y errores. Las rutas personales se sustituyen.', copied: 'Copiado', saved: 'Guardado como archivo', failed: 'No es posible' },
  fr: { copy: 'Copier le journal', hint: 'Copie le journal complet depuis le démarrage de l’app, avec versions et erreurs. Les chemins personnels sont remplacés.', copied: 'Copié', saved: 'Enregistré dans un fichier', failed: 'Impossible' },
};

export function LogCopyButton({ language, api }: { language: Language; api: string }) {
  const t = TEXT[language];
  const [result, setResult] = useState<'copied' | 'saved' | 'failed' | null>(null);
  const copy = async () => {
    let outcome: 'copied' | 'saved' | 'failed' = 'failed';
    try {
      const response = await fetch(`${api}/api/log`);
      if (!response.ok) throw new Error(String(response.status));
      const { text } = await response.json() as { text: string };
      try { await navigator.clipboard.writeText(text); outcome = 'copied'; }
      catch {
        // The browser refuses the clipboard (no permission): a file works everywhere.
        const url = URL.createObjectURL(new Blob([text], { type: 'text/plain;charset=utf-8' }));
        const link = document.createElement('a');
        link.href = url; link.download = 'reco-trainer-log.txt';
        document.body.appendChild(link); link.click(); link.remove();
        window.setTimeout(() => URL.revokeObjectURL(url), 1000);
        outcome = 'saved';
      }
    } catch { /* the button says so */ }
    setResult(outcome);
    window.setTimeout(() => setResult(null), 3000);
  };
  return <button data-hint={t.hint} type="button" className="secondary-button log-copy" onClick={() => void copy()}>{result ? t[result] : t.copy}</button>;
}
