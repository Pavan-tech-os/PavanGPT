export function LogoMark({ size = 32 }) {
  return (
    <span className="logo-mark" style={{ width: size, height: size, borderRadius: size * 0.3 }} aria-hidden="true">
      <svg viewBox="0 0 32 32" width={size * 0.62} height={size * 0.62} fill="none" stroke="#fff"
           strokeWidth="2.8" strokeLinecap="round" strokeLinejoin="round">
        <path d="M10 25V7h8a5.5 5.5 0 0 1 0 11H10" />
      </svg>
    </span>
  );
}

export default function Logo() {
  return (
    <div className="logo">
      <LogoMark />
      <span className="logo-text">PavanGPT</span>
    </div>
  );
}
