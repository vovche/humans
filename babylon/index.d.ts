import type { Scene, Vector3, TransformNode, AbstractMesh } from '@babylonjs/core';
export type Character = 'man' | 'woman' | 'girl' | 'boy';
/** bikini, bandeau, croptop, camisole and swimsuit exist only for the woman */
export type TopId =
  | 'tee'
  | 'longsleeve'
  | 'hoodie'
  | 'shirt'
  | 'tank'
  | 'oversize'
  | 'herosuit'
  | 'bikini'
  | 'bandeau'
  | 'croptop'
  | 'camisole'
  | 'swimsuit'
  | 'combat_shirt';
/** bikini: woman; trunks: man; swimbriefs: both adults */
export type BottomId =
  'jeans' | 'sweatpants' | 'leggings' | 'shorts' | 'skirt' | 'baggy' | 'bikini' | 'swimbriefs' | 'trunks' | 'cargo';
export type PrintId = '67' | 'hero67' | 'comet' | 'npc' | '404' | 'afk' | 'gg' | 'cat' | 'capy' | 'ramen';
/** A ready print, or your own text (up to 4 lines) */
export type Print = PrintId | { id?: PrintId | null; text?: string | null; color?: string; color2?: string } | null;
export type PatternId = 'stripes' | 'checks' | 'dots' | 'stars' | 'hearts' | 'waves' | 'camo' | 'mm14';
export type Pattern = PatternId | { id: PatternId; color?: string; scale?: number } | null;
export interface Item {
  id: string;
  color?: string;
  color2?: string;
}
export interface Look {
  skin?: string;
  eyes?: string;
  lips?: { color?: string; amount?: number };
  hair?: (Item & { tie?: string }) | null;
  brows?: { id?: 'natural' | 'straight' | 'arched' | 'thick' | 'thin'; color?: string } | null;
  beard?: { id: 'stubble' | 'goatee' | 'moustache' | 'beard'; amount?: number; color?: string } | null;
  freckles?: { amount: number };
  blush?: { color?: string; amount: number };
  eyeshadow?: { color?: string; amount: number };
  eyeliner?: { color?: string; amount: number };
  wrinkles?: { amount: number };
  top?: (Item & { id: TopId; print?: Print; printBack?: Print; pattern?: Pattern }) | null;
  outer?: (Item & { id: 'jacket' | 'haori'; print?: Print; pattern?: Pattern }) | null;
  gloves?: (Item & { id: 'gloves' | 'fingerless' | 'gauntlets' }) | null;
  neck?: (Item & { id: 'scarf' | 'tie' | 'chain' }) | null;
  mask?: (Item & { id: 'domino' | 'facemask' }) | null;
  back?: (Item & { id: 'cape' | 'backpack' | 'catpack' | 'wings'; print?: Print }) | null;
  bag?: (Item & { id: 'shopper' | 'handbag' | 'crossbody'; print?: Print }) | null;
  bottom?: (Item & { id: BottomId; pattern?: Pattern }) | null;
  shoes?: (Item & { sole?: string; lace?: string }) | null;
  hat?: Item | null;
  glasses?: (Item & { lens?: string | null; opacity?: number }) | null;
  /** -1..1 (african, asian, age: 0..1) */ face?: Record<string, number>;
  /** weight, muscle: -1..1 */ body?: Record<string, number>;
  expression?: Record<string, number>;
  height?: number;
}
export class Avatar {
  readonly config: Look;
  readonly root: TransformNode;
  heading: number;
  readonly clip: string;
  readonly clips: string[];
  readonly meshes: AbstractMesh[];
  readonly options: Record<string, any>;
  set(change: Look): Promise<this>;
  setExpression(e?: Record<string, number>, seconds?: number): this;
  play(
    clip: string,
    o?: {
      fade?: number;
      speed?: number;
      loop?: boolean;
      restart?: boolean;
      onEnd?: ((a: Avatar) => void) | null;
      then?: string | null;
    },
  ): this;
  setVelocity(v: Vector3 | null): this;
  dispose(): void;
}
export class AvatarLibrary {
  constructor(BABYLON: any, scene: Scene, o?: { models?: string; textures?: string; textureSize?: number });
  create(
    c?: Character,
    look?: Look,
    o?: { clip?: string; position?: Vector3; heading?: number; fade?: number },
  ): Promise<Avatar>;
  spawn(model: string, o?: object): Promise<any>;
  crowd(people: object[], o?: { model?: string; fps?: number; clips?: string[] }): Promise<any>;
  dispose(): void;
}
export class Car {
  static load(BABYLON: any, scene: Scene, baseUrl?: string): Promise<Car>;
  readonly root: TransformNode;
  readonly driver: Avatar | null;
  readonly busy: boolean;
  heading: number;
  speed: number;
  steer: number;
  color: string;
  setDoor(deg: number): void;
  seat(a: Avatar): void;
  entryPoint(a: Avatar, clip?: 'car_enter' | 'carjack_player'): { position: Vector3; heading: number };
  enter(a: Avatar): Promise<boolean>;
  exit(): Promise<boolean>;
  carjack(player: Avatar, driver?: Avatar, o?: { onNpcFree?: (a: Avatar) => void }): Promise<boolean>;
  dispose(): void;
}
export const DEFAULTS: Record<Character, Look>;
export const SLOTS: string[];
/** Drawing functions by id; add your own before creating avatars */
export const PRINTS: Record<string, (x: CanvasRenderingContext2D, color: string, color2: string) => void>;
export const PATTERNS: Record<string, (x: CanvasRenderingContext2D, color: string) => void>;
export type Vehicle = 'motorcycle' | 'bicycle' | 'scooter';
export class Ride {
  static load(BABYLON: any, scene: Scene, kind?: Vehicle, baseUrl?: string): Promise<Ride>;
  readonly kind: Vehicle;
  readonly root: TransformNode;
  readonly rider: Avatar | null;
  readonly busy: boolean;
  readonly meshes: AbstractMesh[];
  heading: number;
  /** m/s */ speed: number;
  /** radians, positive turns right */ steer: number;
  color: string;
  allows(a: Avatar): boolean;
  entryPoint(a: Avatar): { position: Vector3; heading: number };
  seat(a: Avatar): void;
  mount(a: Avatar): Promise<boolean>;
  dismount(): Promise<boolean>;
  dispose(): void;
}
