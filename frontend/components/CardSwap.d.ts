import * as React from "react";

export interface CardProps extends React.HTMLAttributes<HTMLDivElement> {
  customClass?: string;
}

export const Card: React.ForwardRefExoticComponent<CardProps & React.RefAttributes<HTMLDivElement>>;

export interface CardSwapProps {
  width?: number | string;
  height?: number | string;
  cardDistance?: number;
  verticalDistance?: number;
  delay?: number;
  pauseOnHover?: boolean;
  onCardClick?: (idx: number) => void;
  skewAmount?: number;
  easing?: "linear" | "elastic" | string;
  className?: string;
  /** When set, CardSwap runs in controlled mode and animates this index to the front. */
  active?: number;
  children?: React.ReactNode;
}

declare const CardSwap: React.FC<CardSwapProps>;
export default CardSwap;
