// Marine — the sea from the inside: the Abyssal Garden (github.com/youssef22karam/seakelp) grown over the bed of
// the whole archipelago's sea, as the fresh-water kelp grows in its lakes (freshwater/).
//
// The Garden was one hand-laid valley. Here its inhabitants are scattered by environment over an endless bed,
// read at virtual coordinates so a place grows the same things every time, across floating-origin shifts:
//
//   the shallows (1.5 - 12 m)   CORAL REEFS in patches: branching and fan corals in reds, pinks, orange and violet,
//                               organ-pipe tubes, barrel / vase / bowl sponges; turquoise tufts and ribbon grass
//                               between them, the glowing magenta ground cover in the richest spots
//   the shelf (7 - 34 m)        KELP FORESTS: columns of three spiralling strands hung with leaves, standing from
//                               the bed to just under the surface, their crowns trailing there, gold and green
//                               specks of light adrift among them; sponges and corals on the forest floor
//   violet grottos              here and there the kelp and the ribbons turn purple and iridescent
//   everywhere down to 38 m     ribbon weeds (teal, golden), tufts
//   the deep floor              bare: the kelp stops where the light does
//
//   MarineGeometry.js   the models (three levels of detail each)
//   MarineMaterial.js   how they move and what they look like
//   MarineLife.js       schools of reef fish, manta rays
//
// Streaming, per-pass view culling (engine/CellCull.js) and levels of detail work as for the land plants
// (flora/Flora.js): square cells round the eye, every plant routed to its level by its own distance, a plant inside
// a hand-over sent to both levels and cross-faded by the shader. Fresh water is left alone (it has its own growth).
import {
	InstancedBufferGeometry, Float32BufferAttribute, InstancedInterleavedBuffer, InterleavedBufferAttribute, Mesh,
} from '../engine/index.js';
import { LAYERS } from '../core/SceneRenderer.js';
import { ViewCull, CellSet, sectorOrder, visibleRuns, NO_RUNS, CullState } from '../engine/CellCull.js';
import { createMarineMaterial } from './MarineMaterial.js';
import { MarineLife } from './MarineLife.js';
import { SEG_H, rng, buildKelp, buildRibbons, buildTufts, buildSponge, buildCoral, buildTubes } from './MarineGeometry.js';

const TAU = Math.PI * 2;
const CELL = 32; // m, the square the growth streams in
const LAT = 4; // m, the environment lattice inside a cell
const LN = CELL / LAT + 3; // lattice points per side, one beyond each edge (for slopes)
const RECORD = 12; // root x y z + scale | quaternion | tint rgb + height above the bed (kelp segments)
const EMPTY = Object.freeze( { empty: true } );
// the cross-fade between levels of detail (MarineMaterial.js has the same numbers)
const LOD_BAND = 0.2, LOD_BAND_MIN = 2, LOD_JITTER = 0.08;
const LOD_STEP = 2.5, LOD_MARGIN = LOD_STEP + 1;

const sstep = ( a, b, x ) => {

	const t = Math.min( 1, Math.max( 0, ( x - a ) / ( b - a ) ) );
	return t * t * ( 3 - 2 * t );

};
const clamp = ( x, a, b ) => ( x < a ? a : x > b ? b : x );
function hash2( x, z, s ) {

	let h = ( Math.imul( x | 0, 374761393 ) + Math.imul( z | 0, 668265263 ) + Math.imul( s | 0, 1274126177 ) ) >>> 0;
	h = Math.imul( h ^ ( h >>> 13 ), 1274126177 ) >>> 0;
	h = ( h ^ ( h >>> 16 ) ) >>> 0;
	return h / 4294967296;

}
function vnoise( x, z, s ) {

	const xi = Math.floor( x ), zi = Math.floor( z );
	const fx = x - xi, fz = z - zi;
	const u = fx * fx * ( 3 - 2 * fx ), v = fz * fz * ( 3 - 2 * fz );
	const a = hash2( xi, zi, s ), b = hash2( xi + 1, zi, s ), c = hash2( xi, zi + 1, s ), d = hash2( xi + 1, zi + 1, s );
	return ( a + ( b - a ) * u ) * ( 1 - v ) + ( c + ( d - c ) * u ) * v;

}
function hashCell( cx, cz, salt ) {

	let h = ( Math.imul( cx | 0, 73856093 ) ^ Math.imul( cz | 0, 19349663 ) ^ Math.imul( salt | 0, 83492791 ) ) >>> 0;
	h = Math.imul( h ^ ( h >>> 15 ), 2246822507 );
	h = Math.imul( h ^ ( h >>> 13 ), 3266489909 );
	return ( h ^ ( h >>> 16 ) ) >>> 0;

}
// the rotation that stands +y along n, and a turn about +y
function qFromY( nx, ny, nz ) {

	const ax = nz, az = - nx, l = Math.hypot( ax, az );
	if ( l < 1e-5 ) return [ 0, 0, 0, 1 ];
	const a = Math.acos( clamp( ny, - 1, 1 ) ), s = Math.sin( a / 2 ) / l;
	return [ ax * s, 0, az * s, Math.cos( a / 2 ) ];

}
const qYaw = ( a ) => [ 0, Math.sin( a / 2 ), 0, Math.cos( a / 2 ) ];
const qMul = ( a, b ) => [
	a[ 3 ] * b[ 0 ] + a[ 0 ] * b[ 3 ] + a[ 1 ] * b[ 2 ] - a[ 2 ] * b[ 1 ],
	a[ 3 ] * b[ 1 ] - a[ 0 ] * b[ 2 ] + a[ 1 ] * b[ 3 ] + a[ 2 ] * b[ 0 ],
	a[ 3 ] * b[ 2 ] + a[ 0 ] * b[ 1 ] - a[ 1 ] * b[ 0 ] + a[ 2 ] * b[ 3 ],
	a[ 3 ] * b[ 3 ] - a[ 0 ] * b[ 0 ] - a[ 1 ] * b[ 1 ] - a[ 2 ] * b[ 2 ],
];

// Per quality: draw range share, LOD distance scale, density, instance budget, scatter budget (ms a frame), fish to a school.
const TIERS = {
	high: { range: 1.0, lod: 1.0, density: 1.0, cap: 1.0, budget: 1.6, fish: 34 },
	balanced: { range: 0.84, lod: 0.86, density: 0.86, cap: 0.8, budget: 1.4, fish: 26 },
	light: { range: 0.62, lod: 0.72, density: 0.64, cap: 0.55, budget: 1.0, fish: 18 },
};

// far / lod / lod2: draw distance and the two hand-overs in metres (High tier); cap: instances per level;
// thin: the share thinned out of the far water; sway: how far the water can carry it (for the cell bounds)
const SPECIES = [
	{ key: 'kelpBody', far: 105, lod: 20, lod2: 46, cap: [ 420, 1500, 5200 ], thin: 0.45, sway: 2.2, build: ( l ) => buildKelp( l, false, 11 ) },
	{ key: 'kelpCrown', far: 105, lod: 20, lod2: 46, cap: [ 200, 700, 2300 ], thin: 0.45, sway: 2.2, build: ( l ) => buildKelp( l, true, 12 ) },
	{ key: 'ribbonTeal', far: 72, lod: 14, lod2: 32, cap: [ 260, 800, 1900 ], thin: 0.6, sway: 0.6, build: ( l ) => buildRibbons( l, 'teal', 21 ) },
	{ key: 'ribbonGold', far: 72, lod: 14, lod2: 32, cap: [ 200, 600, 1400 ], thin: 0.6, sway: 0.6, build: ( l ) => buildRibbons( l, 'gold', 22 ) },
	{ key: 'tufts', far: 54, lod: 11, lod2: 25, cap: [ 260, 700, 1500 ], thin: 0.65, sway: 0.2, build: ( l ) => buildTufts( l, 'turq', 23 ) },
	{ key: 'carpet', far: 62, lod: 11, lod2: 27, cap: [ 200, 560, 1300 ], thin: 0.6, sway: 0.2, build: ( l ) => buildTufts( l, 'magenta', 24 ) },
	{ key: 'coral', far: 84, lod: 12, lod2: 32, cap: [ 180, 700, 2200 ], thin: 0.55, sway: 0, build: ( l ) => buildCoral( l, false, 200 ) },
	{ key: 'coralFan', far: 84, lod: 12, lod2: 32, cap: [ 140, 520, 1600 ], thin: 0.55, sway: 0, build: ( l ) => buildCoral( l, true, 201 ) },
	{ key: 'tubes', far: 72, lod: 13, lod2: 30, cap: [ 120, 420, 1100 ], thin: 0.55, sway: 0, build: ( l ) => buildTubes( l ) },
	{ key: 'spongeA', far: 84, lod: 14, lod2: 34, cap: [ 110, 380, 1000 ], thin: 0.5, sway: 0, build: ( l ) => buildSponge( l, 0 ) },
	{ key: 'spongeB', far: 84, lod: 14, lod2: 34, cap: [ 110, 380, 1000 ], thin: 0.5, sway: 0, build: ( l ) => buildSponge( l, 1 ) },
	{ key: 'spongeC', far: 84, lod: 14, lod2: 34, cap: [ 110, 380, 1000 ], thin: 0.5, sway: 0, build: ( l ) => buildSponge( l, 2 ) },
];

// the colours of the colonies (linear), the Garden's and a few reef accents
function coralColour( hue ) {

	if ( hue > 0.9 ) return [ 0.55, 0.22, 0.75 ]; // violet
	if ( hue > 0.7 ) return [ 0.88, 0.42, 0.10 ]; // orange
	if ( hue > 0.62 ) return [ 0.30, 0.40, 0.88 ]; // staghorn blue
	if ( hue > 0.55 ) return [ 0.92, 0.74, 0.16 ]; // yellow
	const t = ( hue * 4 ) % 1;
	return [ 0.80 + 0.10 * t, 0.08 + 0.14 * t, 0.10 + 0.30 * t ]; // red to pink
}
function spongeColour( hue ) {

	if ( hue > 0.75 ) return [ 0.44, 0.18, 0.42 ]; // purple
	const t = ( hue * 3 ) % 1;
	return [ 0.60 + 0.04 * t, 0.17 + 0.18 * t, 0.08 + 0.02 * t ]; // rust to amber

}
function tubeColour( hue ) {

	if ( hue > 0.7 ) return [ 0.50, 0.24, 0.72 ];
	if ( hue > 0.35 ) return [ 0.86, 0.66, 0.14 ];
	return [ 0.85, 0.36, 0.12 ];

}

function instancedGeometry( built, room ) {

	const geometry = new InstancedBufferGeometry();
	geometry.setAttribute( 'position', new Float32BufferAttribute( built.pos, 3 ) );
	geometry.setAttribute( 'normal', new Float32BufferAttribute( built.nor, 3 ) );
	geometry.setAttribute( 'uv', new Float32BufferAttribute( built.uv, 2 ) );
	geometry.setAttribute( 'color', new Float32BufferAttribute( built.col, 3 ) );
	geometry.setAttribute( 'aData', new Float32BufferAttribute( built.data, 4 ) );
	geometry.setIndex( Array.from( built.idx ) );
	const data = new Float32Array( Math.max( 1, room ) * RECORD );
	const buffer = new InstancedInterleavedBuffer( data, RECORD );
	geometry.setAttribute( 'aRoot', new InterleavedBufferAttribute( buffer, 4, 0 ) );
	geometry.setAttribute( 'aQuat', new InterleavedBufferAttribute( buffer, 4, 4 ) );
	geometry.setAttribute( 'aTint', new InterleavedBufferAttribute( buffer, 4, 8 ) );
	geometry.instanceCount = 0;
	return { geometry, data, buffer };

}

export class Marine {

	constructor( { scene, data, terrainGPU = null, quality = 'balanced' } ) {

		this.scene = scene;
		this.data = data;
		const t = this.tier = TIERS[ quality ] || TIERS.balanced;
		const { params, material } = createMarineMaterial();
		this.params = params;
		this.material = material;
		this.cull = new ViewCull();
		this.cellSet = new CellSet();
		this.layers = {}; // key -> [ near, mid, far ]
		this.layerList = [];
		this.species = {};
		this.maxRadius = 0;
		for ( const def of SPECIES ) {

			const sp = { ...def, farT: def.far * t.range, lod1T: def.lod * t.lod, lod2T: def.lod2 * t.lod };
			const w1 = Math.max( LOD_BAND_MIN, sp.lod1T * LOD_BAND ), w2 = Math.max( LOD_BAND_MIN, sp.lod2T * LOD_BAND );
			sp.out0 = ( sp.lod1T + w1 ) / ( 1 - LOD_JITTER ) + LOD_MARGIN;
			sp.in1 = ( sp.lod1T - w1 ) / ( 1 + LOD_JITTER ) - LOD_MARGIN;
			sp.out1 = ( sp.lod2T + w2 ) / ( 1 - LOD_JITTER ) + LOD_MARGIN;
			sp.in2 = ( sp.lod2T - w2 ) / ( 1 + LOD_JITTER ) - LOD_MARGIN;
			this.maxRadius = Math.max( this.maxRadius, sp.farT );
			const trio = [ 0, 1, 2 ].map( ( tier ) => this._layer( sp, def.build( tier ), Math.ceil( def.cap[ tier ] * t.cap ), tier ) );
			sp.reach = Math.max( trio[ 0 ].built.reach, trio[ 1 ].built.reach, trio[ 2 ].built.reach ) + 0.2;
			this.layers[ sp.key ] = trio;
			this.species[ sp.key ] = sp;

		}
		this.cells = new Map();
		this.queue = [];
		this._ccx = NaN;
		this._ccz = NaN;
		this._ox = NaN;
		this._oz = NaN;
		this._rvx = NaN;
		this._rvz = NaN;
		this._dirty = true;
		this._sinceRebuild = 0;
		this._scratch = new Float32Array( 1 << 15 );
		this._scratchAt = 0;
		this.planted = 0;
		const n = LN * LN;
		this._L = { h: new Float32Array( n ), sea: new Uint8Array( n ) };
		this._ws = { h: 0, wet: 0, swamp: 0, fresh: 0, body: 1, level: 0, seaDist: 0 };
		this._e = { h: 0, sl: 0, gx: 0, gz: 0, sea: false, vx: 0, vz: 0 };
		this.life = new MarineLife( { scene, terrain: terrainGPU, each: t.fish } );

	}

	_layer( sp, built, cap, tier ) {

		const inst = instancedGeometry( built, cap );
		const mesh = new Mesh( inst.geometry, this.material );
		mesh.name = 'marine ' + sp.key + ' lod' + tier;
		mesh.frustumCulled = false;
		mesh.castShadow = false;
		mesh.receiveShadow = true;
		mesh.staticVelocity = true;
		mesh.visible = false;
		mesh.layers.set( LAYERS.OPAQUE );
		mesh.renderOrder = tier === 0 ? - 23 : tier === 1 ? - 22 : - 21; // before the ground, nearest first
		// drawParams: [ fadeFar, -, where this level fades in (0: the nearest), where it fades out (1e6: the
		//               farthest), the band's share, the level, the far thinning ]
		mesh.drawParams = [
			sp.farT, 0, tier === 0 ? 0 : tier === 1 ? sp.lod1T : sp.lod2T,
			tier === 0 ? sp.lod1T : tier === 1 ? sp.lod2T : 1e6, LOD_BAND, tier, sp.thin,
		];
		this.scene.add( mesh );
		const layer = {
			...inst, built, mesh, capacity: cap, n: 0, w: 0, spans: [], runs: [], tier,
			gap: Math.max( 1, Math.round( 2500 / Math.max( 1, built.triangles ) ) ),
		};
		mesh.onBeforeRender = ( _r, _s, camera ) => { mesh.instanceRanges = this._runs( layer, camera ); };
		this.layerList.push( layer );
		return layer;

	}

	// ------------------------------------------------------------------------------- the environment

	// the bed under one cell, on a lattice: its height, and whether the water over it is the sea
	_lattice( x0, z0 ) {

		const L = this._L, o = this._ws, d = this.data;
		let any = false;
		for ( let j = 0; j < LN; j ++ ) {

			const vz = z0 + ( j - 1 ) * LAT;
			for ( let i = 0; i < LN; i ++ ) {

				d.worldSample( x0 + ( i - 1 ) * LAT, vz, o );
				const k = j * LN + i;
				const sea = o.body <= 1 && ! o.wet;
				L.h[ k ] = o.h;
				L.sea[ k ] = sea ? 1 : 0;
				if ( sea && o.h < - 1.2 && o.h > - 39 ) any = true;

			}

		}
		return any;

	}

	_env( rx, rz, x0, z0 ) {

		const L = this._L, e = this._e;
		const fx = rx / LAT + 1, fz = rz / LAT + 1;
		const i = Math.min( LN - 2, Math.floor( fx ) ), j = Math.min( LN - 2, Math.floor( fz ) );
		const tx = fx - i, tz = fz - j, k = j * LN + i;
		e.h = ( L.h[ k ] * ( 1 - tx ) + L.h[ k + 1 ] * tx ) * ( 1 - tz ) + ( L.h[ k + LN ] * ( 1 - tx ) + L.h[ k + LN + 1 ] * tx ) * tz;
		e.sea = L.sea[ k ] + L.sea[ k + 1 ] + L.sea[ k + LN ] + L.sea[ k + LN + 1 ] === 4;
		const kn = Math.round( fz ) * LN + Math.round( fx );
		e.gx = ( L.h[ kn + 1 ] - L.h[ kn - 1 ] ) / ( 2 * LAT );
		e.gz = ( L.h[ kn + LN ] - L.h[ kn - LN ] ) / ( 2 * LAT );
		e.sl = 1 - 1 / Math.hypot( 1, Math.hypot( e.gx, e.gz ) );
		e.vx = x0 + rx;
		e.vz = z0 + rz;
		return e;

	}

	// where the kelp forests stand, the violet grottos, the reefs, the lush spots of the bed, the magenta carpets
	_forest( x, z ) { return sstep( 0.47, 0.62, 0.6 * vnoise( x / 85, z / 85, 11 ) + 0.4 * vnoise( x / 31, z / 31, 12 ) ); }
	_violet( x, z ) { return sstep( 0.63, 0.74, vnoise( x / 140, z / 140, 13 ) ); }
	_reef( x, z ) { return sstep( 0.4, 0.58, 0.65 * vnoise( x / 44, z / 44, 14 ) + 0.35 * vnoise( x / 15, z / 15, 15 ) ); }
	_lush( x, z ) { return 0.35 + 0.65 * sstep( 0.4, 0.7, vnoise( x / 52, z / 52, 16 ) ); }

	// the bed's true height at a virtual place (the window's own, so a plant stands on what is drawn)
	_bedAt( vx, vz, fallback ) {

		const d = this.data;
		const y = d.heightAt( vx - d.offsetX, vz - d.offsetZ );
		return y > - 80 ? y : fallback;

	}

	// ------------------------------------------------------------------------------- one cell of growth

	_generate( cx, cz ) {

		const d = this.data;
		const x0 = cx * CELL, z0 = cz * CELL;
		// (an island whose grid is not built yet: ask again later)
		const desc = d.descriptorAt( x0 + CELL / 2, z0 + CELL / 2 );
		if ( desc && ! d.gridFor( desc ) && Math.max( Math.abs( x0 - desc.cx ), Math.abs( z0 - desc.cz ) ) < desc.half + 600 ) return null;
		if ( ! this._lattice( x0, z0 ) ) return EMPTY;
		const dens = this.tier.density;
		const r = rng( hashCell( cx, cz, 0x5ea ) );
		const recs = {};
		const put = ( key, x, y, z, s, q, c0, c1, c2, c3 ) => { ( recs[ key ] || ( recs[ key ] = [] ) ).push( x, y, z, s, q[ 0 ], q[ 1 ], q[ 2 ], q[ 3 ], c0, c1, c2, c3 ); };
		let any = false;

		// ---- kelp columns
		let n = Math.round( CELL / 3.4 ), st = CELL / n;
		for ( let gz = 0; gz < n; gz ++ ) for ( let gx = 0; gx < n; gx ++ ) {

			const rx = ( gx + r() ) * st, rz = ( gz + r() ) * st, roll = r();
			const e = this._env( rx, rz, x0, z0 );
			if ( ! e.sea ) continue;
			const lat = - e.h;
			if ( lat < 6.5 || lat > 37 || e.sl > 0.5 ) continue;
			const ok = sstep( 6.5, 9, lat ) * ( 1 - sstep( 31, 37, lat ) ) * ( 1 - sstep( 0.3, 0.5, e.sl ) );
			if ( roll >= ( 0.8 * this._forest( e.vx, e.vz ) + 0.018 ) * ok * dens ) continue;
			const y = this._bedAt( e.vx, e.vz, e.h ), depth = - y;
			// from the bed to just under the surface; now and then a younger, shorter one
			const H = Math.min( 34, depth - ( 0.9 + 2.4 * r() ) ) * ( r() < 0.22 ? 0.5 + 0.35 * r() : 1 );
			if ( H < 4.5 ) continue;
			const segs = Math.max( 1, Math.round( H / ( SEG_H * ( 0.9 + 0.25 * r() ) ) ) );
			const s = clamp( H / ( SEG_H * segs ), 0.62, 1.45 );
			const q = qYaw( r() * TAU );
			const warm = 0.85 + 0.3 * r(), bright = 0.85 + 0.3 * r(), violet = this._violet( e.vx, e.vz ) > r() ? 1 : 0;
			for ( let k = 0; k < segs; k ++ ) put( k === segs - 1 ? 'kelpCrown' : 'kelpBody', rx, y - 0.1 + k * SEG_H * s, rz, s, q, warm, bright, violet, k * SEG_H * s );
			any = true;

		}

		// ---- the plants of the bed
		n = Math.round( CELL / 2.67 ); st = CELL / n;
		for ( let gz = 0; gz < n; gz ++ ) for ( let gx = 0; gx < n; gx ++ ) {

			const rx = ( gx + r() ) * st, rz = ( gz + r() ) * st, roll = r();
			const e = this._env( rx, rz, x0, z0 );
			if ( ! e.sea ) continue;
			const lat = - e.h;
			if ( lat < 1.8 || lat > 38 || e.sl > 0.55 ) continue;
			const ok = sstep( 1.8, 3.2, lat ) * ( 1 - sstep( 30, 38, lat ) ) * dens;
			const lush = this._lush( e.vx, e.vz ), violet = this._violet( e.vx, e.vz ), reef = this._reef( e.vx, e.vz ) * ( 1 - sstep( 10, 15, lat ) );
			const pTeal = 0.11 * lush * ok;
			const pGold = 0.07 * Math.max( violet, lush * 0.45 ) * ok;
			const pTurq = 0.1 * lush * sstep( 0.42, 0.6, vnoise( e.vx / 11, e.vz / 11, 18 ) ) * ok;
			const pCarpet = 0.42 * sstep( 0.6, 0.72, vnoise( e.vx / 23, e.vz / 23, 17 ) ) * ( 0.3 + 0.7 * Math.max( violet, reef ) ) * ok;
			let key = null;
			let u = roll;
			if ( u < pTeal ) key = 'ribbonTeal';
			else if ( ( u -= pTeal ) < pGold ) key = 'ribbonGold';
			else if ( ( u -= pGold ) < pTurq ) key = 'tufts';
			else if ( ( u -= pTurq ) < pCarpet ) key = 'carpet';
			if ( ! key ) continue;
			const y = this._bedAt( e.vx, e.vz, e.h ), depth = - y;
			if ( depth < 1.6 ) continue;
			const ribbon = key === 'ribbonTeal' || key === 'ribbonGold';
			const s = ribbon ? Math.min( 0.55 + 0.7 * r(), ( depth - 0.3 ) / 3.2 ) : 0.8 + 0.6 * r();
			put( key, rx, y, rz, s, qYaw( r() * TAU ), 0.85 + 0.3 * r(), 0.85 + 0.3 * r(), ribbon && violet > r() ? 1 : 0, 0 );
			any = true;

		}

		// ---- corals and sponges: reefs in the shallows, a scatter on the forest floor
		n = Math.round( CELL / 2.13 ); st = CELL / n;
		for ( let gz = 0; gz < n; gz ++ ) for ( let gx = 0; gx < n; gx ++ ) {

			const rx = ( gx + r() ) * st, rz = ( gz + r() ) * st, roll = r();
			const e = this._env( rx, rz, x0, z0 );
			if ( ! e.sea ) continue;
			const lat = - e.h;
			if ( lat < 1.3 || lat > 38 ) continue;
			const shallow = 0.72 * this._reef( e.vx, e.vz ) * sstep( 1.3, 2.2, lat ) * ( 1 - sstep( 10, 15, lat ) );
			const deep = sstep( 3, 6, lat ) * ( 1 - sstep( 30, 38, lat ) ) * ( 0.025 + 0.05 * this._forest( e.vx, e.vz ) + 0.06 * this._violet( e.vx, e.vz ) );
			const p = ( shallow + deep ) * dens * ( 1 - sstep( 0.45, 0.7, e.sl ) );
			if ( roll >= p ) continue;
			const y = this._bedAt( e.vx, e.vz, e.h ), depth = - y;
			if ( depth < 1.2 ) continue;
			const onReef = r() * ( shallow + deep ) < shallow;
			const pick = r();
			// neighbours share a colour: the hue drifts slowly over the bed
			const hue = ( vnoise( e.vx / 7, e.vz / 7, 31 ) * 3 + r() * 0.08 ) % 1;
			let key, col, s;
			if ( pick < ( onReef ? 0.36 : 0.18 ) ) { key = 'coral'; col = coralColour( hue ); s = ( 0.5 + r() ) * 1.25; }
			else if ( pick < ( onReef ? 0.58 : 0.3 ) ) { key = 'coralFan'; col = coralColour( ( hue + 0.37 ) % 1 ); s = ( 0.5 + r() ) * 1.35; }
			else if ( pick < ( onReef ? 0.7 : 0.45 ) ) { key = 'tubes'; col = tubeColour( hue ); s = 0.6 + 0.8 * r(); }
			else { key = [ 'spongeA', 'spongeB', 'spongeC' ][ ( r() * 3 ) | 0 ]; col = spongeColour( hue ); s = ( 0.4 + 0.65 * r() ) * ( r() < 0.1 ? 1.6 : 1 ) * 1.15; }
			s = Math.min( s, ( depth - 0.35 ) / 1.5 );
			if ( s < 0.25 ) continue;
			// it stands out of the bed, leaning a little with the slope
			const l = Math.hypot( e.gx, 1, e.gz );
			let ux = - e.gx / l, uy = 1 / l + 1.0, uz = - e.gz / l;
			const ul = Math.hypot( ux, uy, uz );
			ux /= ul; uy /= ul; uz /= ul;
			const q = qMul( qFromY( ux, uy, uz ), qYaw( r() * TAU ) );
			const b = 0.82 + 0.36 * r();
			put( key, rx, y - 0.1 * s, rz, s, q, col[ 0 ] * b, col[ 1 ] * b, col[ 2 ] * b, 0 );
			any = true;

		}

		if ( ! any ) return EMPTY;
		const cell = { empty: false, recs: {}, bb: null, count: 0 };
		let x0b = Infinity, y0b = Infinity, z0b = Infinity, x1b = - Infinity, y1b = - Infinity, z1b = - Infinity;
		for ( const key in recs ) {

			const a = cell.recs[ key ] = new Float32Array( recs[ key ] );
			cell.count += a.length / RECORD;
			const sp = this.species[ key ];
			for ( let i = 0; i < a.length; i += RECORD ) {

				const rad = sp.reach * a[ i + 3 ] + sp.sway + 0.25;
				const x = a[ i ], y = a[ i + 1 ], z = a[ i + 2 ];
				if ( x - rad < x0b ) x0b = x - rad;
				if ( x + rad > x1b ) x1b = x + rad;
				if ( y - rad < y0b ) y0b = y - rad;
				if ( y + rad > y1b ) y1b = y + rad;
				if ( z - rad < z0b ) z0b = z - rad;
				if ( z + rad > z1b ) z1b = z + rad;

			}

		}
		cell.bb = [ x0b, y0b, z0b, x1b, y1b, z1b ];
		return cell;

	}

	// ------------------------------------------------------------------------------- the buffers

	_runs( layer, camera ) {

		if ( ! camera || ! camera.projectionMatrix || ! camera.matrixWorldInverse || camera.isShadowCamera ) return NO_RUNS;
		const spans = layer.spans;
		if ( ! spans.length ) return NO_RUNS;
		if ( CullState.drawWhole ) {

			let a = Infinity, b = 0;
			for ( let i = 0; i < spans.length; i += 3 ) { a = Math.min( a, spans[ i + 1 ] ); b = Math.max( b, spans[ i + 1 ] + spans[ i + 2 ] ); }
			return [ a, b - a ];

		}
		const view = this.cull.view( camera );
		return visibleRuns( spans, this.cellSet, view, layer.runs[ view.slot ] || ( layer.runs[ view.slot ] = [] ), layer.gap );

	}

	_take( n ) {

		if ( this._scratchAt + n > this._scratch.length ) {

			this._scratch = new Float32Array( Math.max( this._scratch.length * 2, n * 4 ) );
			this._scratchAt = 0;

		}
		return this._scratchAt;

	}

	// hand a run of plants to a level of detail; if its budget is full they go to the next coarser one, marked (a
	// negative scale) so that level draws them whole however near they are
	_route( c, trio, tier, src ) {

		const count = src.length / RECORD;
		let t = tier;
		while ( t < 2 && trio[ t ].n + count > trio[ t ].capacity ) t ++;
		const layer = trio[ t ];
		if ( layer.n + count > layer.capacity ) return;
		if ( t !== tier ) {

			const start = this._take( src.length );
			const S = this._scratch;
			S.set( src, start );
			for ( let i = start + 3, e = start + src.length; i < e; i += RECORD ) S[ i ] = - Math.abs( S[ i ] );
			this._scratchAt = start + src.length;
			src = S.subarray( start, start + src.length );

		}
		layer.n += count;
		c.jobs.push( layer, src );

	}

	_rebuild( vx, vz ) {

		this._dirty = false;
		this._sinceRebuild = 0;
		this._rvx = vx;
		this._rvz = vz;
		this._scratchAt = 0;
		const d = this.data;
		for ( const l of this.layerList ) { l.n = 0; l.w = 0; l.spans.length = 0; }
		const R = this.maxRadius;
		const n = Math.ceil( ( R + CELL ) / CELL );
		const list = [];
		for ( let dz = - n; dz <= n; dz ++ ) {

			for ( let dx = - n; dx <= n; dx ++ ) {

				const cx = this._ccx + dx, cz = this._ccz + dz;
				const cell = this.cells.get( cx + ',' + cz );
				if ( ! cell || cell.empty ) continue;
				const dist = Math.hypot( ( cx + 0.5 ) * CELL - vx, ( cz + 0.5 ) * CELL - vz );
				if ( dist > R + CELL ) continue;
				const bx = cx * CELL - d.offsetX, bz = cz * CELL - d.offsetZ;
				list.push( { cell, dist, bx, bz, mx: bx + CELL * 0.5, mz: bz + CELL * 0.5, jobs: [] } );

			}

		}
		list.sort( ( a, b ) => a.dist - b.dist );
		// pass 1: every plant to the level(s) of detail it can be seen in from here (as Flora.js does)
		const ex = vx - d.offsetX, ez = vz - d.offsetZ;
		const HALF = CELL * 0.7072;
		let planted = 0;
		for ( const c of list ) {

			for ( const key in c.cell.recs ) {

				const sp = this.species[ key ];
				if ( c.dist - CELL * 0.72 > sp.farT ) continue;
				const all = c.cell.recs[ key ];
				const trio = this.layers[ key ];
				const lo = c.dist - HALF, hi = c.dist + HALF;
				planted += all.length / RECORD;
				if ( hi < sp.in1 ) { this._route( c, trio, 0, all ); continue; }
				if ( lo > sp.out0 && hi < sp.in2 ) { this._route( c, trio, 1, all ); continue; }
				if ( lo > sp.out1 ) { this._route( c, trio, 2, all ); continue; }
				for ( let tier = 0; tier < 3; tier ++ ) {

					const a = tier === 0 ? - 1 : tier === 1 ? sp.in1 : sp.in2;
					const b = tier === 0 ? sp.out0 : tier === 1 ? sp.out1 : Infinity;
					if ( hi <= a || lo >= b ) continue;
					const start = this._take( all.length );
					const S = this._scratch;
					let w = start;
					for ( let i = 0; i < all.length; i += RECORD ) {

						const dd = Math.hypot( c.bx + all[ i ] - ex, c.bz + all[ i + 2 ] - ez );
						if ( dd <= a || dd >= b ) continue;
						for ( let k = 0; k < RECORD; k ++ ) S[ w + k ] = all[ i + k ];
						w += RECORD;

					}
					this._scratchAt = w;
					if ( w > start ) this._route( c, trio, tier, S.subarray( start, w ) );

				}

			}

		}
		// pass 2: written in sector order, for tight view culling
		const order = sectorOrder( list, ex, ez, CELL );
		this.cellSet.begin( list.length );
		for ( const c of list ) {

			const b = c.cell.bb;
			this.cellSet.set( c.idx, c.bx + b[ 0 ], b[ 1 ], c.bz + b[ 2 ], c.bx + b[ 3 ], b[ 4 ], c.bz + b[ 5 ] );

		}
		for ( const c of order ) {

			const jobs = c.jobs;
			for ( let j = 0; j < jobs.length; j += 2 ) {

				const layer = jobs[ j ], src = jobs[ j + 1 ], count = src.length / RECORD;
				const dst = layer.data, base = layer.w * RECORD;
				dst.set( src, base );
				for ( let i = base, e = base + src.length; i < e; i += RECORD ) { dst[ i ] += c.bx; dst[ i + 2 ] += c.bz; }
				layer.spans.push( c.idx, layer.w, count );
				layer.w += count;

			}
			c.jobs = null;

		}
		for ( const layer of this.layerList ) {

			layer.geometry.instanceCount = layer.n;
			layer.mesh.visible = layer.n > 0;
			if ( layer.n === 0 ) continue;
			if ( Array.isArray( layer.buffer.updateRanges ) ) {

				layer.buffer.updateRanges.length = 0;
				layer.buffer.updateRanges.push( { start: 0, count: layer.n * RECORD } );

			}
			layer.buffer.needsUpdate = true;

		}
		this.planted = planted;

	}

	// ------------------------------------------------------------------------------- streaming

	warm( cameraPos, budgetMs = 300 ) {

		this.update( 0, { position: cameraPos }, false, budgetMs, true );

	}

	update( dt, camera, shifting = false, budgetMs = this.tier.budget, force = false ) {

		const d = this.data, P = this.params.fields;
		P.eye.value.copy( camera.position );
		P.offset.value.set( d.offsetX, d.offsetZ );
		this.life.update( camera );
		if ( shifting ) return;

		const vx = camera.position.x + d.offsetX, vz = camera.position.z + d.offsetZ;
		const offsetMoved = d.offsetX !== this._ox || d.offsetZ !== this._oz;
		if ( offsetMoved ) {

			this._ox = d.offsetX;
			this._oz = d.offsetZ;
			this._dirty = true;

		}
		const ccx = Math.floor( vx / CELL ), ccz = Math.floor( vz / CELL );
		if ( ccx !== this._ccx || ccz !== this._ccz || offsetMoved ) {

			this._ccx = ccx;
			this._ccz = ccz;
			this._dirty = true;
			const R = this.maxRadius + CELL;
			const n = Math.ceil( R / CELL );
			this.queue.length = 0;
			for ( let dz = - n; dz <= n; dz ++ ) {

				for ( let dx = - n; dx <= n; dx ++ ) {

					const dist = Math.hypot( dx, dz ) * CELL;
					if ( dist > R ) continue;
					if ( ! this.cells.has( ( ccx + dx ) + ',' + ( ccz + dz ) ) ) this.queue.push( [ ccx + dx, ccz + dz, dist ] );

				}

			}
			this.queue.sort( ( a, b ) => a[ 2 ] - b[ 2 ] );
			if ( this.cells.size > 900 ) {

				for ( const key of this.cells.keys() ) {

					const [ x, z ] = key.split( ',' ).map( Number );
					if ( Math.abs( x - ccx ) > n + 4 || Math.abs( z - ccz ) > n + 4 ) this.cells.delete( key );

				}

			}

		}
		const t0 = performance.now();
		while ( this.queue.length && performance.now() - t0 < budgetMs ) {

			const [ cx, cz ] = this.queue.shift();
			const cell = this._generate( cx, cz );
			if ( ! cell ) continue;
			this.cells.set( cx + ',' + cz, cell );
			if ( ! cell.empty ) this._dirty = true;

		}
		this._sinceRebuild ++;
		const lodMoved = Math.hypot( vx - this._rvx, vz - this._rvz ) > LOD_STEP;
		if ( lodMoved ) this._dirty = true;
		if ( this._dirty && ( force || offsetMoved || lodMoved || ! this.queue.length || this._sinceRebuild >= 12 ) ) this._rebuild( vx, vz );

	}

	stats() {

		return { planted: this.planted, cells: this.cells.size, pending: this.queue.length };

	}

}
