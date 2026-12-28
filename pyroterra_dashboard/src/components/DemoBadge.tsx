import { FlaskConical, Info } from "lucide-react";

interface DemoBadgeProps {
  label?: string;
  variant?: "demo" | "placeholder" | "frozen";
  className?: string;
}

export function DemoBadge({
  label = "DEMO DATA",
  variant = "demo",
  className = "",
}: DemoBadgeProps) {
  const styles =
    variant === "frozen"
      ? "bg-[#3ea36b]/15 text-[#7ee0a8] border-[#3ea36b]/40"
      : variant === "placeholder"
        ? "bg-[#36b5c9]/12 text-[#7ce1f0] border-[#36b5c9]/35"
        : "bg-[#f5a623]/14 text-[#ffd07a] border-[#f5a623]/40";

  const Icon = variant === "demo" ? FlaskConical : Info;

  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-semibold tracking-wider uppercase whitespace-nowrap ${styles} ${className}`}
    >
      <Icon className="h-3 w-3 shrink-0" aria-hidden="true" />
      <span>{label}</span>
    </span>
  );
}
