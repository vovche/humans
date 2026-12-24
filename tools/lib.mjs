import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
export const root = fileURLToPath(new URL('../', import.meta.url));
export const CHARACTERS = ['man', 'woman', 'girl', 'boy'];
export const ADULTS = ['man', 'woman'];
export const ADULT_ONLY_ITEMS = [
  'bikini',
  'bandeau',
  'croptop',
  'camisole',
  'swimsuit',
  'swimbriefs',
  'trunks',
  'combat_shirt',
  'field_jacket',
  'vest',
  'cargo',
  'combat_helmet',
  'beret',
];
export const ADULT_ONLY_CLIPS = [
  'boxing',
  'punch',
  'kick',
  'guard',
  'block',
  'hit_head',
  'hit_body',
  'knockdown',
  'drive',
  'car_enter',
  'car_exit',
  'carjack_player',
  'carjack_npc',
  'moto_ride',
];
export const info = (model) => JSON.parse(readFileSync(`${root}models/human_${model}.json`, 'utf8'));
/** The JSON chunk of a GLB file */
export function glb(file) {
  const b = readFileSync(root + file);
  if (b.toString('latin1', 0, 4) !== 'glTF' || b.readUInt32LE(8) !== b.length)
    throw new Error(`${file} is not a complete GLB`);
  return JSON.parse(b.toString('utf8', 20, 20 + b.readUInt32LE(12)));
}
