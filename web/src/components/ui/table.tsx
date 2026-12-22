import { cn } from "@/lib/utils";

/** 첫 칸은 왼쪽, 나머지는 숫자라 오른쪽으로 맞춘다. */
export function Table({ className, ...props }: React.ComponentProps<"table">) {
  return <table className={cn("w-full border-separate border-spacing-0 tabular-nums", className)} {...props} />;
}

export function TableHead({ className, ...props }: React.ComponentProps<"th">) {
  return (
    <th
      scope="col"
      className={cn(
        "border-b border-[#d9d9d9] px-2 py-[9px] text-right text-[13px] font-medium whitespace-nowrap text-muted-foreground first:text-left",
        className,
      )}
      {...props}
    />
  );
}

export function TableRowName({ className, ...props }: React.ComponentProps<"th">) {
  return (
    <th
      scope="row"
      className={cn("border-b px-2 py-[9px] text-left text-sm font-semibold whitespace-nowrap", className)}
      {...props}
    />
  );
}

export function TableCell({ className, ...props }: React.ComponentProps<"td">) {
  return <td className={cn("border-b px-2 py-[9px] text-right text-sm whitespace-nowrap", className)} {...props} />;
}
