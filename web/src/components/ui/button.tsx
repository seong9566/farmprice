import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const buttonVariants = cva(
  "inline-flex shrink-0 items-center justify-center gap-1.5 rounded font-semibold whitespace-nowrap transition-colors disabled:pointer-events-none disabled:opacity-50 [&_svg]:pointer-events-none [&_svg]:shrink-0",
  {
    variants: {
      variant: {
        default: "bg-primary text-primary-foreground hover:bg-primary-hover",
        outline: "border border-[#d9d9d9] bg-background font-normal text-[#444444] hover:bg-muted",
        /** 고를 수 있는 것 중 하나. aria-pressed로 고른 것을 알린다. */
        choice:
          "border border-transparent bg-muted font-medium text-[#444444] aria-pressed:border-primary aria-pressed:bg-accent aria-pressed:font-bold aria-pressed:text-accent-foreground",
        link: "text-primary underline underline-offset-[3px]",
        kakao: "bg-[#FEE500] text-black/85",
      },
      size: {
        default: "h-11 px-4 text-base",
        lg: "h-12 px-4 text-base",
        sm: "h-11 px-3.5 text-[15px]",
        inline: "min-h-11 text-base",
      },
    },
    defaultVariants: { variant: "default", size: "default" },
  },
);

export function Button({
  className,
  variant,
  size,
  ...props
}: React.ComponentProps<"button"> & VariantProps<typeof buttonVariants>) {
  return (
    <button type="button" data-slot="button" className={cn(buttonVariants({ variant, size }), className)} {...props} />
  );
}
