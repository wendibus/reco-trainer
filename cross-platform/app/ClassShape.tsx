/** One shape per class, so that classes differ by more than their colour. */
export default function ClassShape({ name, color }: { name: string; color: string }) {
  const shape = name === 'ball' || name === 'puck' ? <circle cx="10" cy="10" r="9" fill={color} />
    : name === 'referee' ? <path d="M10 1l9.5 18H.5z" fill={color} />
    : name === 'player' || name === 'goalkeeper' ? <path d="M1.5 1.5h17v17h-17z" fill={color} />
    : <circle cx="10" cy="10" r="7" fill="none" stroke={color} strokeWidth="4.5" />;
  return <svg className="class-shape" width="16" height="16" viewBox="0 0 20 20" aria-hidden="true">{shape}</svg>;
}
