import { cn } from "@/lib/utils";

export function Card({ className, ...props }: React.ComponentProps<"section">) {
  return <section className={cn("min-w-0 rounded-xl bg-card px-[26px] py-6 shadow-card", className)} {...props} />;
}

export function CardTitle({ className, ...props }: React.ComponentProps<"h2">) {
  return <h2 className={cn("text-lg leading-6 font-bold tracking-[-0.4px]", className)} {...props} />;
}

export function CardNote({ className, ...props }: React.ComponentProps<"p">) {
  return <p className={cn("text-[13px] leading-[1.6] text-muted-foreground", className)} {...props} />;
}
