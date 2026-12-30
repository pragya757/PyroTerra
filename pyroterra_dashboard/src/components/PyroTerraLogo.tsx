export type PyroTerraLogoVariant = "full" | "icon";
export type PyroTerraLogoSize = "xs" | "sm" | "md" | "lg";
export type PyroTerraLogoTheme = "dark" | "light";

interface PyroTerraLogoProps {
  /** "full" renders the official mark with PyroTerra wordmark; "icon" renders only the mark. */
  variant?: PyroTerraLogoVariant;
  /** Consistent responsive sizing presets across headers, footers, heroes, and empty states. */
  size?: PyroTerraLogoSize;
  /** Theme adjusts wordmark/subtitle text contrast only; artwork keeps original colours. */
  theme?: PyroTerraLogoTheme;
  /** Subtitle rendered beneath the wordmark in "full" mode. Pass null to hide. */
  subtitle?: string | null;
  /** Mark decorative instances when adjacent text already names PyroTerra. */
  decorative?: boolean;
  className?: string;
}

function joinCls(...parts: Array<string | false | null | undefined>): string {
  return parts.filter(Boolean).join(" ");
}

const SIZE_MAP: Record<PyroTerraLogoSize, { img: string; px: number; title: string; sub: string; gap: string }> = {
  xs: { img: "h-5 w-5", px: 20, title: "text-[12px]", sub: "text-[8px]", gap: "gap-1.5" },
  sm: { img: "h-7 w-7", px: 28, title: "text-[13px]", sub: "text-[9px]", gap: "gap-2" },
  md: { img: "h-9 w-9", px: 36, title: "text-[15px]", sub: "text-[10px]", gap: "gap-2.5" },
  lg: { img: "h-12 w-12", px: 48, title: "text-xl", sub: "text-[11px]", gap: "gap-3" },
};

/**
 * Centralized official PyroTerra logo component.
 * Uses the transparent PNG master derived strictly from the supplied artwork,
 * preserving original colours, proportions, and white internal strokes on dark & light surfaces.
 */
export function PyroTerraLogo({
  variant = "full",
  size = "md",
  theme = "dark",
  subtitle = "Full-Stack Geospatial",
  decorative = false,
  className,
}: PyroTerraLogoProps) {
  const s = SIZE_MAP[size];
  const isLight = theme === "light";

  const mark = (
    <img
      src="/brand/pyroterra-logo-mark-256.png"
      srcSet="/brand/pyroterra-logo-mark-256.png 1x, /brand/pyroterra-logo-mark.png 2x"
      alt={decorative ? "" : variant === "icon" ? "PyroTerra" : ""}
      aria-hidden={decorative || variant === "full" ? true : undefined}
      width={s.px}
      height={s.px}
      decoding="async"
      draggable={false}
      className={joinCls("shrink-0 select-none aspect-square object-contain", s.img)}
    />
  );

  if (variant === "icon") {
    return <span className={joinCls("inline-flex shrink-0 items-center justify-center", className)}>{mark}</span>;
  }

  return (
    <span className={joinCls("inline-flex shrink-0 items-center", s.gap, className)}>
      {mark}
      <span className="flex flex-col leading-tight">
        <span className={joinCls("font-bold tracking-tight", s.title, isLight ? "text-slate-900" : "text-white")}>
          Pyro<span className="text-[#ff7a2f]">Terra</span>
        </span>
        {subtitle && (
          <span
            className={joinCls(
              "font-medium tracking-wider uppercase",
              s.sub,
              isLight ? "text-slate-600" : "text-[#8fa197]"
            )}
          >
            {subtitle}
          </span>
        )}
      </span>
    </span>
  );
}
