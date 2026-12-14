/** Wire and application types mirroring `server/src/wire.rs` 1:1. */

export type LonLat = [number, number];
export type BBoxWgs = [number, number, number, number];
export type AerialLook = 'crisp' | 'vivid' | 'dark' | 'raw';

export interface AppConfig {
  bounds: BBoxWgs;
  nObjects: number;
  nCoarse: number;
  hasPoly: boolean;
  year: number;
  border: LonLat[] | null;
  selfHostedMaxZ: number;
  model: string;
  device: string;
}

export interface JoinMeta {
  rel: 'near' | 'far' | 'inside';
  dist_m: number;
  lhs: string;
  rhs: string;
}

export interface MatchItem {
  id: number;
  lon: number;
  lat: number;
  bbox_wgs: BBoxWgs;
  area: number;
  scale?: number;
  score: number;
  prob: number | null;
  poly: LonLat[];
}

export interface ViewportObject {
  id: number;
  lon: number;
  lat: number;
  area: number;
  bbox_wgs: BBoxWgs;
  poly: LonLat[];
}

export interface SearchMeta {
  sid: string;
  mode: string;
  year: number;
  is_prob: boolean;
  ms: number;
  n_objects: number;
  total_matches: number;
  suggested_th: number;
  min_score: number;
  max_score: number;
  candidates: MatchItem[];
  anchors?: MatchItem[];
  join?: JoinMeta | null;
}

export interface DecodedSearch {
  meta: SearchMeta;
  /** Pre-projected Web Mercator triples `[mx, my, score]` ready for WebGL2 upload. */
  heatF32: Float32Array;
  heatCount: number;
}

export interface RefineTile {
  id: number;
  area: number;
  score: number;
  prob: number | null;
  state: 0 | 1;
}

export interface CountStratum {
  name: string;
  label: string;
  N: number;
  remaining: number;
}

export interface CountSample {
  id: number;
  stratum: string;
  score: number;
  prob: number | null;
  area: number;
  hit: 0 | 1;
}

export interface CountSession {
  sid: string;
  query: string;
  n_objects?: number;
  pool_total?: number;
  pool_kind?: 'stage1' | 'stage2' | string;
  is_prob?: boolean;
  strata: CountStratum[];
  drawn: CountSample[];
}

export interface Camera {
  lon: number;
  lat: number;
  zoom: number;
  width: number;
  height: number;
}

export interface TileEntry {
  img: ImageBitmap | null;
  tex: WebGLTexture | null;
  ok: boolean;
  miss: boolean;
  readyAt: number;
}

export interface PlaceLabel {
  name: string;
  lon: number;
  lat: number;
  minZ: number;
  maxZ: number;
  big?: boolean;
}

export interface StarterQuery {
  label: string;
  q?: string;
  fly?: [number, number, number];
  rare?: boolean;
}

declare global {
  interface Window {
    CTRLF_CONF: AppConfig;
  }
}
