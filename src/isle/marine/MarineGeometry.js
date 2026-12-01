// What grows and lives in the sea, sculpted: the models of the kelp forest, the ribbon weeds, the glowing ground
// cover, the corals, the sponges, the reef fish and the manta ray.
//
// All of it is the Abyssal Garden's (github.com/youssef22karam/seakelp, source/src/world.js + shaders.js), carried
// over shape for shape: its leaf (a blade bent along its length, twisted, widest where `shape` says, pointed at
// both ends), its kelp column (strands spiralling up, leaves hung all along them, specks of light adrift among
// them), its branching and fan corals, its three lathe-turned sponges, its organ-pipe tubes, its manta and its fish.
//
// There, every leaf was an instance of its own and the vertex stage built the blade. Here the sea is endless and
// streamed round the eye, so the leaves are baked into models instead:
//
//   kelp        one SEGMENT of a column (SEG_H metres at scale 1), stacked to whatever height the water allows: any
//               number of `body` segments and a `crown` on top. Three strands turn a third of a circle per segment,
//               so a segment's strands end exactly where the next one's begin.
//   the rest    a whole plant, clump or animal each.
//
// Every model comes in three levels of detail (fewer, larger leaves; coarser tubes) that the scatter cross-fades
// between (Marine.js). The vertex layout is the one MarineMaterial.js reads:
//
//   position, normal
//   uv       leaf: x = across the blade (-1 .. 1), y = along it (0 .. 1)   bead: its corner (-1 .. 1)
//            solid: x = 1 for coral (pale growing tips), y = ambient occlusion
//   color    leaf / stem / bead: its colour       solid: white (the colony's colour is the instance's tint)
//   aData    x = how far the water moves it (m, already weighted along the blade)   bead: its size (m)
//            y = phase of that motion                                               bead: its twinkle seed
//            z = what it is (KIND)
//            w = leaf: its own glow (the magenta ground cover)   bead: hue of its light
const { sin, cos, min, max, abs, floor, round, PI, pow, hypot, exp } = Math;
const TAU = PI * 2;

export const KIND = { SOLID: 0, LEAF: 1, STEM: 2, BEAD: 3 };
export const SEG_H = 6;

export function rng( seed ) {

	let a = seed >>> 0;
	return () => {

		a = ( a + 0x6d2b79f5 ) >>> 0;
		let t = a;
		t = Math.imul( t ^ ( t >>> 15 ), t | 1 );
		t ^= t + Math.imul( t ^ ( t >>> 7 ), t | 61 );
		return ( ( t ^ ( t >>> 14 ) ) >>> 0 ) / 4294967296;

	};

}
const clamp = ( x, a, b ) => ( x < a ? a : x > b ? b : x );
const mix = ( a, b, t ) => a + ( b - a ) * t;
const mix3 = ( a, b, t ) => [ mix( a[ 0 ], b[ 0 ], t ), mix( a[ 1 ], b[ 1 ], t ), mix( a[ 2 ], b[ 2 ], t ) ];
const nrm = ( v ) => { const l = hypot( v[ 0 ], v[ 1 ], v[ 2 ] ) || 1; return [ v[ 0 ] / l, v[ 1 ] / l, v[ 2 ] / l ]; };

function ihash( x, y, z ) {

	let h = Math.imul( x | 0, 374761393 ) ^ Math.imul( y | 0, 668265263 ) ^ Math.imul( z | 0, 1440662683 );
	h = Math.imul( h ^ ( h >>> 13 ), 1274126177 );
	return ( ( h ^ ( h >>> 16 ) ) >>> 0 ) / 4294967296;

}
function vnoise3( x, y, z ) {

	const xi = floor( x ), yi = floor( y ), zi = floor( z );
	let fx = x - xi, fy = y - yi, fz = z - zi;
	fx = fx * fx * ( 3 - 2 * fx ); fy = fy * fy * ( 3 - 2 * fy ); fz = fz * fz * ( 3 - 2 * fz );
	const at = ( i, j, k ) => ihash( xi + i, yi + j, zi + k );
	const a = mix( mix( at( 0, 0, 0 ), at( 1, 0, 0 ), fx ), mix( at( 0, 1, 0 ), at( 1, 1, 0 ), fx ), fy );
	const b = mix( mix( at( 0, 0, 1 ), at( 1, 0, 1 ), fx ), mix( at( 0, 1, 1 ), at( 1, 1, 1 ), fx ), fy );
	return mix( a, b, fz );

}
function fbm3( x, y, z, o = 2 ) {

	let a = 0.5, s = 0, n = 0;
	for ( let i = 0; i < o; i ++ ) { s += a * vnoise3( x, y, z ); n += a; x *= 2.03; y *= 2.03; z *= 2.03; a *= 0.5; }
	return s / n;

}

// ------------------------------------------------------------------------------------------ the mesh builder
class MB {

	constructor() {

		this.pos = []; this.nor = []; this.uv = []; this.col = []; this.data = []; this.idx = [];
		this.auto = []; // vertices whose normal is worked out from the faces they are in

	}
	get count() { return this.pos.length / 3; }
	v( p, n, uv, col, data ) {

		const i = this.count;
		this.pos.push( p[ 0 ], p[ 1 ], p[ 2 ] );
		if ( n ) this.nor.push( n[ 0 ], n[ 1 ], n[ 2 ] );
		else { this.nor.push( 0, 0, 0 ); this.auto.push( i ); }
		this.uv.push( uv[ 0 ], uv[ 1 ] );
		this.col.push( col[ 0 ], col[ 1 ], col[ 2 ] );
		this.data.push( data[ 0 ], data[ 1 ], data[ 2 ], data[ 3 ] );
		return i;

	}
	tri( a, b, c ) { this.idx.push( a, b, c ); }
	quad( a, b, c, d ) { this.idx.push( a, b, c, a, c, d ); }

	// The Abyssal Garden's leaf. b: where it is attached; yaw, tilt (from upright): the way it sets out; bend: how
	// far it curls over; rows: cross-sections along it (>= 3). o.shp: where it is widest and how blunt; o.wav: how
	// much the water waves it; o.s1, o.s2: its two random numbers; o.sway: extra motion for the plants of the bed.
	leaf( b, yaw, tilt, len, wid, bend, rows, o ) {

		const cy = cos( yaw ), sy = sin( yaw ), ct = cos( tilt ), st = sin( tilt );
		const d = [ st * cy, ct, st * sy ], pe = [ ct * cy, - st, ct * sy ], sd = [ - sy, 0, cy ];
		const k = ( bend - 0.3 ) * 2 * 1.7, ka = abs( k ) < 0.06 ? 0.06 : k;
		const shp = o.shp || [ 0.5, 0.32 ], wav = o.wav ?? 1.9, s1 = o.s1 ?? 0.5, s2 = o.s2 ?? 0.5;
		const first = this.count;
		for ( let j = 0; j < rows; j ++ ) {

			const v = sin( j / ( rows - 1 ) * PI / 2 );
			const sK = sin( ka * v ), cK = cos( ka * v );
			const along = sK / ka, over = ( 1 - cK ) / ka;
			const c = [ b[ 0 ] + len * ( d[ 0 ] * along + pe[ 0 ] * over ), b[ 1 ] + len * ( d[ 1 ] * along + pe[ 1 ] * over ), b[ 2 ] + len * ( d[ 2 ] * along + pe[ 2 ] * over ) ];
			const N = [ pe[ 0 ] * cK - d[ 0 ] * sK, pe[ 1 ] * cK - d[ 1 ] * sK, pe[ 2 ] * cK - d[ 2 ] * sK ];
			const tw = ( s1 - 0.5 ) * 2.4 * v, cT = cos( tw ), sT = sin( tw );
			const S = [ sd[ 0 ] * cT + N[ 0 ] * sT, sd[ 1 ] * cT + N[ 1 ] * sT, sd[ 2 ] * cT + N[ 2 ] * sT ];
			const N2 = [ N[ 0 ] * cT - sd[ 0 ] * sT, N[ 1 ] * cT - sd[ 1 ] * sT, N[ 2 ] * cT - sd[ 2 ] * sT ];
			const shape = pow( max( sin( PI * pow( v, shp[ 0 ] ) ), 0 ), shp[ 1 ] );
			const half = wid * 0.5 * shape;
			const amp = len * 0.1 * wav * v * v + ( o.sway || 0 ) * v;
			const phase = s1 * 30 + v * ( 3 + 5 * s2 );
			const col = typeof o.col === 'function' ? o.col( v ) : o.col;
			for ( const u of [ - 1, 1 ] ) {

				this.v( [ c[ 0 ] + S[ 0 ] * half * u, c[ 1 ] + S[ 1 ] * half * u, c[ 2 ] + S[ 2 ] * half * u ],
					nrm( [ N2[ 0 ] + S[ 0 ] * u * 0.55, N2[ 1 ] + S[ 1 ] * u * 0.55, N2[ 2 ] + S[ 2 ] * u * 0.55 ] ),
					[ u, v ], col, [ amp, phase, KIND.LEAF, o.emi || 0 ] );

			}

		}
		for ( let j = 0; j < rows - 1; j ++ ) {

			const a = first + j * 2;
			this.tri( a, a + 1, a + 2 );
			this.tri( a + 1, a + 3, a + 2 );

		}

	}

	// a round tube along a polyline. rad( k ): radius at point k; o.aux( k ): its shade; o.kind; o.col; o.flag (uv.x)
	tube( pts, rad, sides, o = {} ) {

		const rings = [], kind = o.kind ?? KIND.SOLID, col = o.col || [ 1, 1, 1 ], flag = o.flag || 0;
		let ux = 0.31, uy = 0.9, uz = 0.3;
		for ( let k = 0; k < pts.length; k ++ ) {

			const p = pts[ k ], a = pts[ max( k - 1, 0 ) ], b = pts[ min( k + 1, pts.length - 1 ) ];
			const t = nrm( [ b[ 0 ] - a[ 0 ], b[ 1 ] - a[ 1 ], b[ 2 ] - a[ 2 ] ] );
			const s = nrm( [ uy * t[ 2 ] - uz * t[ 1 ], uz * t[ 0 ] - ux * t[ 2 ], ux * t[ 1 ] - uy * t[ 0 ] ] );
			ux = t[ 1 ] * s[ 2 ] - t[ 2 ] * s[ 1 ]; uy = t[ 2 ] * s[ 0 ] - t[ 0 ] * s[ 2 ]; uz = t[ 0 ] * s[ 1 ] - t[ 1 ] * s[ 0 ];
			const r = typeof rad === 'function' ? rad( k ) : rad, ring = [];
			const aux = o.aux ? o.aux( k ) : min( 1, 0.35 + 0.65 * k / ( pts.length - 1 ) );
			for ( let i = 0; i < sides; i ++ ) {

				const an = i / sides * TAU, ca = cos( an ), sa = sin( an );
				const n = [ s[ 0 ] * ca + ux * sa, s[ 1 ] * ca + uy * sa, s[ 2 ] * ca + uz * sa ];
				ring.push( this.v( [ p[ 0 ] + n[ 0 ] * r, p[ 1 ] + n[ 1 ] * r, p[ 2 ] + n[ 2 ] * r ], n, [ flag, aux ], col, [ 0, 0, kind, 0 ] ) );

			}
			rings.push( ring );

		}
		for ( let k = 0; k < rings.length - 1; k ++ ) for ( let i = 0; i < sides; i ++ ) {

			const i2 = ( i + 1 ) % sides;
			this.quad( rings[ k ][ i ], rings[ k ][ i2 ], rings[ k + 1 ][ i2 ], rings[ k + 1 ][ i ] );

		}
		if ( o.cap !== false ) {

			const e = pts[ pts.length - 1 ], a = pts[ pts.length - 2 ];
			const c = this.v( e, nrm( [ e[ 0 ] - a[ 0 ], e[ 1 ] - a[ 1 ], e[ 2 ] - a[ 2 ] ] ), [ flag, o.aux ? o.aux( pts.length - 1 ) : 1 ], col, [ 0, 0, kind, 0 ] );
			const ring = rings[ rings.length - 1 ];
			for ( let i = 0; i < sides; i ++ ) this.tri( ring[ i ], ring[ ( i + 1 ) % sides ], c );

		}
		return rings;

	}

	// a speck of light: four corners at one point, opened toward the eye by the vertex stage
	bead( c, size, hue, seed ) {

		const a = this.count;
		for ( const [ x, y ] of [ [ - 1, - 1 ], [ 1, - 1 ], [ 1, 1 ], [ - 1, 1 ] ] ) this.v( c, [ 0, 1, 0 ], [ x, y ], [ 1, 1, 1 ], [ size, seed, KIND.BEAD, hue ] );
		this.quad( a, a + 1, a + 2, a + 3 );

	}

	build() {

		const P = this.pos, I = this.idx, N = this.nor;
		if ( this.auto.length ) {

			const acc = new Float32Array( P.length );
			for ( let t = 0; t < I.length; t += 3 ) {

				const a = I[ t ] * 3, b = I[ t + 1 ] * 3, c = I[ t + 2 ] * 3;
				const ux = P[ b ] - P[ a ], uy = P[ b + 1 ] - P[ a + 1 ], uz = P[ b + 2 ] - P[ a + 2 ];
				const vx = P[ c ] - P[ a ], vy = P[ c + 1 ] - P[ a + 1 ], vz = P[ c + 2 ] - P[ a + 2 ];
				const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
				for ( const k of [ a, b, c ] ) { acc[ k ] += nx; acc[ k + 1 ] += ny; acc[ k + 2 ] += nz; }

			}
			for ( const i of this.auto ) {

				const l = hypot( acc[ i * 3 ], acc[ i * 3 + 1 ], acc[ i * 3 + 2 ] ) || 1;
				N[ i * 3 ] = acc[ i * 3 ] / l; N[ i * 3 + 1 ] = acc[ i * 3 + 1 ] / l; N[ i * 3 + 2 ] = acc[ i * 3 + 2 ] / l;

			}

		}
		let reach = 0;
		for ( let i = 0; i < P.length; i += 3 ) reach = max( reach, hypot( P[ i ], P[ i + 1 ], P[ i + 2 ] ) );
		return {
			pos: new Float32Array( P ), nor: new Float32Array( N ), uv: new Float32Array( this.uv ), col: new Float32Array( this.col ),
			data: new Float32Array( this.data ), idx: new Uint32Array( I ), reach, triangles: I.length / 3,
		};

	}

}

// ------------------------------------------------------------------------------------------------- the kelp
// (the Garden's colours are authored for its own exposure: each kind is brought into this scene's albedo range here)
const lift = ( c, k ) => [ c[ 0 ] * k, c[ 1 ] * k, c[ 2 ] * k ];
const KELP_A = lift( [ 0.11, 0.125, 0.022 ], 1.9 ), KELP_B = lift( [ 0.04, 0.10, 0.04 ], 1.9 ), KELP_GOLD = lift( [ 0.25, 0.17, 0.025 ], 1.9 ), KELP_STEM = lift( [ 0.10, 0.11, 0.035 ], 1.7 );

// One segment of a kelp column. crown: the top one, its strands drawing together, its leaves smaller, and a few
// long blades trailing from the tip the way a canopy lies under the surface.
export function buildKelp( lod, crown, seed ) {

	const r = rng( seed ), rr = ( a, b ) => a + ( b - a ) * r();
	const g = new MB();
	const H = SEG_H, turn = TAU / 3 / H, sr = 0.44;
	const radius = ( h ) => ( crown ? sr * ( 1 - 0.74 * h / H ) : sr );
	const stemAt = ( s, h ) => { const a = s * TAU / 3 + h * turn, q = radius( h ); return [ cos( a ) * q, h, sin( a ) * q ]; };
	// the strands
	if ( lod < 2 ) {

		const n = lod ? 3 : 6;
		for ( let s = 0; s < 3; s ++ ) {

			const pts = [];
			for ( let i = 0; i <= n; i ++ ) pts.push( stemAt( s, H * i / n ) );
			g.tube( pts, ( k ) => ( lod ? 0.046 : 0.032 ) * ( crown ? 1 - 0.5 * k / n : 1 ), lod ? 3 : 4, { kind: KIND.STEM, col: KELP_STEM, cap: crown, aux: () => 1 } );

		}

	} else {

		g.tube( [ [ 0, 0, 0 ], [ 0, H / 2, 0 ], [ 0, H, 0 ] ], ( k ) => ( crown ? 0.09 - 0.03 * k : 0.09 ), 3, { kind: KIND.STEM, col: KELP_STEM, cap: crown, aux: () => 1 } );

	}
	// the leaves: fewer and larger as the model coarsens, so the column keeps its bulk
	const perM = [ 11, 5.5, 2.7 ][ lod ], rows = [ 5, 4, 3 ][ lod ], wide = [ 1.45, 1.95, 2.8 ][ lod ], long = [ 1.3, 1.5, 1.8 ][ lod ];
	const n = round( H * perM );
	for ( let i = 0; i < n; i ++ ) {

		const t = ( i + r() ) / n, h = t * H * ( crown ? 0.97 : 1 );
		const p = stemAt( floor( r() * 3 ), h );
		const taper = crown ? 1 - 0.5 * t * t : 1;
		const L = ( ( 0.55 + 0.75 * r() * r() ) * taper * rr( 0.8, 1.2 ) + 0.25 ) * 1.15 * long;
		const tilt = crown ? mix( rr( 0.4, 1.0 ), rr( 0.15, 0.45 ), t ) : rr( 0.38, 1.0 );
		const s1 = r(), s2 = r();
		const col = s2 > 0.72 ? KELP_GOLD : mix3( KELP_A, KELP_B, s1 );
		g.leaf( p, r() * TAU, tilt, L, ( L * rr( 0.15, 0.21 ) + 0.03 ) * wide, rr( 0.38, 0.95 ), rows, { col, shp: [ 0.5, 0.32 ], wav: 1.9, s1, s2 } );

	}
	if ( crown ) {

		const top = [ 0, H * 0.97, 0 ];
		for ( let i = [ 6, 4, 3 ][ lod ]; i > 0; i -- ) {

			const s1 = r(), s2 = r(), L = rr( 1.7, 2.9 ) * long;
			g.leaf( top, r() * TAU, rr( 0.95, 1.45 ), L, L * rr( 0.13, 0.17 ) * wide, rr( 0.35, 0.6 ), rows, { col: s2 > 0.6 ? KELP_GOLD : mix3( KELP_A, KELP_B, s1 ), shp: [ 0.5, 0.32 ], wav: 2.2, s1, s2 } );

		}

	}
	// the specks of gold and green light adrift in the column
	for ( let i = [ 26, 9, 0 ][ lod ]; i > 0; i -- ) {

		const h = r() * H, a = r() * TAU, q = rr( 0.2, 1.1 ) * ( crown ? 1 - 0.5 * h / H : 1 );
		g.bead( [ cos( a ) * q, h, sin( a ) * q ], rr( 0.018, 0.05 ), r() * 0.6, r() );

	}
	return g.build();

}

// ------------------------------------------------------------------------------------- the plants of the bed
const PLANT = {
	// teal ribbon grass, now and then a wine-red blade (the Garden's type 2)
	teal: { a: lift( [ 0.05, 0.20, 0.16 ], 1.7 ), b: lift( [ 0.12, 0.26, 0.22 ], 1.7 ), alt: lift( [ 0.30, 0.14, 0.24 ], 1.7 ), altAt: 0.85, shp: [ 0.45, 0.35 ], wav: 2.2, emi: 0 },
	// golden-brown ribbons (type 4)
	gold: { a: lift( [ 0.30, 0.15, 0.02 ], 1.4 ), b: lift( [ 0.42, 0.25, 0.04 ], 1.4 ), alt: lift( [ 0.42, 0.25, 0.04 ], 1.4 ), altAt: 2, shp: [ 0.5, 0.4 ], wav: 1.8, emi: 0 },
	// turquoise tufts (type 7)
	turq: { a: [ 0.05, 0.40, 0.36 ], b: [ 0.10, 0.52, 0.58 ], alt: [ 0.10, 0.52, 0.58 ], altAt: 2, shp: [ 0.6, 0.5 ], wav: 1, emi: 0.04 },
	// the glowing magenta ground cover (type 5)
	magenta: { a: lift( [ 0.85, 0.05, 0.40 ], 0.9 ), b: lift( [ 0.60, 0.10, 0.80 ], 0.9 ), alt: lift( [ 0.95, 0.25, 0.55 ], 0.9 ), altAt: 0.75, shp: [ 0.6, 0.6 ], wav: 1, emi: 0.3 },
};
const plantCol = ( P, s1, s2, step = false ) => ( s2 > P.altAt ? P.alt : step ? ( s1 > 0.7 ? P.b : P.a ) : mix3( P.a, P.b, s1 ) );

// a clump of long ribbon leaves rising from one spot
export function buildRibbons( lod, type, seed ) {

	const r = rng( seed ), rr = ( a, b ) => a + ( b - a ) * r();
	const g = new MB(), P = PLANT[ type ];
	const rows = [ 5, 4, 3 ][ lod ], wide = [ 1.1, 1.5, 2.2 ][ lod ];
	for ( let i = [ 14, 8, 4 ][ lod ]; i > 0; i -- ) {

		const a = r() * TAU, q = r() * 0.5, s1 = r(), s2 = r();
		g.leaf( [ cos( a ) * q, - 0.15, sin( a ) * q ], a, rr( 0.05, 0.6 ), rr( 1.0, 3.0 ), rr( 0.13, 0.26 ) * wide, rr( 0.3, 0.8 ), rows,
			{ col: plantCol( P, s1, s2 ), shp: P.shp, wav: P.wav, s1, s2, sway: 0.22, emi: P.emi } );

	}
	return g.build();

}

// a patch of small tufts: turquoise (loose, knee-high) or the dense glowing magenta carpet with its pink sparks
export function buildTufts( lod, type, seed ) {

	const r = rng( seed ), rr = ( a, b ) => a + ( b - a ) * r();
	const g = new MB(), P = PLANT[ type ], carpet = type === 'magenta';
	const tufts = carpet ? [ 34, 14, 6 ][ lod ] : [ 8, 5, 3 ][ lod ];
	const each = carpet ? [ 3, 2, 2 ][ lod ] : [ 4, 3, 2 ][ lod ];
	const wide = carpet ? [ 1.25, 1.9, 3.0 ][ lod ] : [ 1.5, 2.0, 2.8 ][ lod ];
	const R = carpet ? 1.3 : 0.9;
	for ( let i = 0; i < tufts; i ++ ) {

		const a = r() * TAU, q = Math.sqrt( r() ) * R, yaw = r() * TAU;
		const x = cos( a ) * q, z = sin( a ) * q;
		for ( let j = 0; j < each; j ++ ) {

			const s1 = r(), s2 = r();
			const L = carpet ? rr( 0.12, 0.32 ) : rr( 0.3, 0.85 );
			g.leaf( [ x + rr( - 0.06, 0.06 ), - 0.05, z + rr( - 0.06, 0.06 ) ], yaw + j * TAU / each + rr( - 0.4, 0.4 ), rr( 0.12, 0.8 ), L,
				( carpet ? rr( 0.05, 0.09 ) : rr( 0.07, 0.13 ) ) * wide, rr( 0.3, 0.75 ), 3, { col: plantCol( P, s1, s2, carpet ), shp: P.shp, wav: P.wav, s1, s2, sway: 0.03, emi: P.emi } );

		}

	}
	if ( carpet ) for ( let i = [ 7, 3, 0 ][ lod ]; i > 0; i -- ) {

		const a = r() * TAU, q = Math.sqrt( r() ) * R;
		g.bead( [ cos( a ) * q, rr( 0.1, 0.3 ), sin( a ) * q ], rr( 0.012, 0.024 ), 0.82 + r() * 0.18, r() );

	}
	return g.build();

}

// ------------------------------------------------------------------------------------- sponges and corals
// the Garden's three sponges, turned on a lathe: [ radius, height, shade ] up the outside, over the rim, down the throat
const SPONGES = [
	{ prof: [ [ 0, 0, 0.5 ], [ 0.34, 0, 0.6 ], [ 0.5, 0.2, 0.85 ], [ 0.6, 0.6, 1 ], [ 0.55, 0.95, 1 ], [ 0.47, 1.08, 1 ], [ 0.38, 1.1, 0.9 ], [ 0.3, 1.0, 0.45 ], [ 0.26, 0.6, 0.15 ], [ 0, 0.35, 0.05 ] ], lump: 0.3, ribs: 9 }, // barrel
	{ prof: [ [ 0, 0, 0.5 ], [ 0.2, 0, 0.6 ], [ 0.26, 0.5, 0.85 ], [ 0.4, 1.25, 1 ], [ 0.4, 1.42, 1 ], [ 0.33, 1.48, 0.9 ], [ 0.26, 1.38, 0.4 ], [ 0.18, 0.8, 0.12 ], [ 0, 0.5, 0.05 ] ], lump: 0.35, ribs: 8 }, // vase
	{ prof: [ [ 0, 0, 0.5 ], [ 0.5, 0, 0.7 ], [ 0.72, 0.18, 1 ], [ 0.74, 0.38, 1 ], [ 0.62, 0.5, 0.9 ], [ 0.48, 0.42, 0.45 ], [ 0.4, 0.2, 0.15 ], [ 0, 0.14, 0.06 ] ], lump: 0.25, ribs: 10 }, // bowl
];
export function buildSponge( lod, which ) {

	const g = new MB(), S = SPONGES[ which ], seg = [ 14, 9, 6 ][ lod ];
	const rings = [];
	for ( const [ rad, h, ao ] of S.prof ) {

		const ring = [];
		for ( let s = 0; s < seg; s ++ ) {

			const a = s / seg * TAU;
			const rl = rad * ( 1 + S.lump * ( fbm3( cos( a ) * 1.5 + h * 2 + which * 7.1, h * 3, sin( a ) * 1.5, 2 ) - 0.5 ) + 0.07 * cos( S.ribs * a + h * 1.5 ) );
			ring.push( g.v( [ cos( a ) * rl, h, sin( a ) * rl ], null, [ 0, ao ], [ 1, 1, 1 ], [ 0, 0, KIND.SOLID, 0 ] ) );

		}
		rings.push( ring );

	}
	for ( let k = 0; k < rings.length - 1; k ++ ) for ( let s = 0; s < seg; s ++ ) {

		const s2 = ( s + 1 ) % seg;
		g.quad( rings[ k ][ s ], rings[ k + 1 ][ s ], rings[ k + 1 ][ s2 ], rings[ k ][ s2 ] );

	}
	return g.build();

}

// the Garden's coral: a trunk that forks and forks again (fan: all in one plane), paler toward its growing tips
export function buildCoral( lod, fan, seed ) {

	const r = rng( seed ), rr = ( a, b ) => a + ( b - a ) * r();
	const g = new MB();
	const thick = [ 1, 1.3, 1.8 ][ lod ], reachK = [ 1, 1.22, 1.6 ][ lod ];
	const br = ( p, d, rad, len, depth ) => {

		const pts = [ p ];
		let q = p;
		for ( let i = 0; i < 3; i ++ ) {

			d = nrm( [ d[ 0 ] + rr( - 0.3, 0.3 ), d[ 1 ] + rr( - 0.1, 0.3 ), d[ 2 ] + ( fan ? rr( - 0.05, 0.05 ) : rr( - 0.3, 0.3 ) ) ] );
			q = [ q[ 0 ] + d[ 0 ] * len / 3, q[ 1 ] + d[ 1 ] * len / 3, q[ 2 ] + d[ 2 ] * len / 3 ];
			pts.push( q );

		}
		if ( ! depth ) pts.push( [ q[ 0 ] + d[ 0 ] * rad * 1.6, q[ 1 ] + d[ 1 ] * rad * 1.6, q[ 2 ] + d[ 2 ] * rad * 1.6 ] );
		const use = lod === 0 && depth ? [ 0, 1, 3 ] : depth ? [ 0, 3 ] : [ 0, 3, 4 ];
		g.tube( use.map( ( i ) => pts[ i ] ), ( k ) => ( use[ k ] > 3 ? rad * 0.36 : rad * ( 1 - 0.22 * use[ k ] / 3 ) ) * thick, lod === 0 && depth ? 4 : 3,
			{ flag: 1, cap: ! depth, aux: ( k ) => clamp( 1 - ( depth + 1 - min( use[ k ], 3 ) / 3 ) / 5, 0, 1 ) } );
		if ( depth > 0 ) {

			const n = 2 + ( r() < 0.5 ? 1 : 0 );
			for ( let i = 0; i < n; i ++ ) br( q, nrm( [ d[ 0 ] + rr( - 0.8, 0.8 ), d[ 1 ] + rr( - 0.1, 0.5 ), d[ 2 ] + ( fan ? rr( - 0.08, 0.08 ) : rr( - 0.8, 0.8 ) ) ] ), rad * 0.78, len * 0.8, depth - 1 );

		}

	};
	const n0 = fan ? 1 : 2 + floor( r() * 2 );
	for ( let i = 0; i < n0; i ++ ) br( [ rr( - 0.08, 0.08 ), 0, rr( - 0.08, 0.08 ) ], nrm( [ rr( - 0.5, 0.5 ), 1, fan ? 0 : rr( - 0.5, 0.5 ) ] ), fan ? 0.06 : 0.08, ( fan ? 0.5 : 0.45 ) * reachK, [ 3, 2, 1 ][ lod ] );
	return g.build();

}

// organ-pipe tubes: a cluster of leaning pipes, each with a rim and a dark throat
export function buildTubes( lod ) {

	const r = rng( 210 ), rr = ( a, b ) => a + ( b - a ) * r();
	const g = new MB(), segs = [ 3, 2, 1 ][ lod ], sides = [ 7, 5, 4 ][ lod ];
	for ( let i = [ 8, 6, 4 ][ lod ]; i > 0; i -- ) {

		const a = r() * TAU, r0 = rr( 0, 0.28 ), h = rr( 0.45, 1.1 ), rad = rr( 0.07, 0.12 ) * [ 1, 1.15, 1.4 ][ lod ], lean = rr( 0.05, 0.3 ), pts = [];
		for ( let k = 0; k <= segs; k ++ ) pts.push( [ cos( a ) * ( r0 + lean * k / segs * h ), h * k / segs, sin( a ) * ( r0 + lean * k / segs * h ) ] );
		const rings = g.tube( pts, ( k ) => rad * ( 0.8 + 0.25 * k / segs ), sides, { cap: false, aux: ( k ) => 0.35 + 0.65 * k / segs } );
		const e = pts[ segs ], c = g.v( [ e[ 0 ], e[ 1 ] - rad * 1.2, e[ 2 ] ], [ 0, 1, 0 ], [ 0, 0.05 ], [ 1, 1, 1 ], [ 0, 0, KIND.SOLID, 0 ] );
		const ring = rings[ rings.length - 1 ];
		for ( let s = 0; s < sides; s ++ ) g.tri( ring[ s ], ring[ ( s + 1 ) % sides ], c );

	}
	return g.build();

}

// ----------------------------------------------------------------------------------------------- the animals
// The Garden's manta ray: span along x (half span 1), nose toward +z. uv.x = the span coordinate the wings beat by
// (0 along the tail, +-0.1 on the two horns), uv.y = 1.
export function buildManta() {

	const g = new MB(), NU = 36, M = 12, rings = [];
	const put = ( x, y, z, u ) => g.v( [ x, y, z ], null, [ u, 1 ], [ 1, 1, 1 ], [ 0, 0, KIND.SOLID, 0 ] );
	for ( let j = 0; j <= NU; j ++ ) {

		const u = j / NU * 2 - 1, au = abs( u );
		let zl = 0.52 - 0.74 * pow( au, 1.35 ) + 0.07 * exp( - pow( ( au - 0.13 ) / 0.05, 2 ) ) - 0.05 * exp( - pow( au / 0.05, 2 ) ) - 0.08 * pow( au, 5 );
		const zt = - 0.5 + 0.3 * pow( au, 0.8 ) + 0.02 - 0.08 * pow( au, 5 );
		if ( zl < zt + 0.004 ) zl = zt + 0.004;
		const th = 0.08 * pow( 1 - au, 1.15 ) + 0.004 + 0.12 * exp( - pow( u / 0.2, 2 ) ), ring = [];
		for ( let k = 0; k < M; k ++ ) {

			const a = k / M * TAU;
			ring.push( put( u, th * sin( a ) * ( 0.62 + 0.38 * cos( a ) ), mix( zt, zl, 0.5 + 0.5 * cos( a ) ), u ) );

		}
		rings.push( ring );

	}
	for ( let j = 0; j < NU; j ++ ) for ( let k = 0; k < M; k ++ ) {

		const k2 = ( k + 1 ) % M;
		g.quad( rings[ j ][ k ], rings[ j + 1 ][ k ], rings[ j + 1 ][ k2 ], rings[ j ][ k2 ] );

	}
	const tail = [];
	for ( let i = 0; i <= 8; i ++ ) tail.push( [ 0, 0, - 0.42 - i * 0.19 ] );
	let first = g.count;
	g.tube( tail, ( k ) => 0.016 * ( 1 - k / 9 ), 4 );
	for ( let i = first; i < g.count; i ++ ) { g.uv[ i * 2 ] = 0; g.uv[ i * 2 + 1 ] = 1; }
	for ( const sx of [ - 1, 1 ] ) {

		first = g.count;
		g.tube( [ [ sx * 0.12, - 0.02, 0.48 ], [ sx * 0.135, - 0.05, 0.6 ], [ sx * 0.115, - 0.09, 0.69 ], [ sx * 0.085, - 0.125, 0.74 ] ], ( k ) => 0.045 * ( 1 - k / 4.4 ), 5 );
		for ( let i = first; i < g.count; i ++ ) { g.uv[ i * 2 ] = sx * 0.1; g.uv[ i * 2 + 1 ] = 1; }

	}
	return g.build();

}

// The Garden's fish, a unit long, nose toward +z: five sections and a forked tail.
export function buildFish() {

	const g = new MB();
	const Z = [ 0.5, 0.3, 0.05, - 0.22, - 0.34 ], Hh = [ 0.01, 0.13, 0.17, 0.09, 0.035 ], W = [ 0.01, 0.05, 0.065, 0.03, 0.012 ], rings = [];
	const put = ( x, y, z ) => g.v( [ x, y, z ], null, [ 0, 1 ], [ 1, 1, 1 ], [ 0, 0, KIND.SOLID, 0 ] );
	for ( let i = 0; i < 5; i ++ ) {

		const ring = [];
		for ( let k = 0; k < 6; k ++ ) { const a = k / 6 * TAU; ring.push( put( cos( a ) * W[ i ], sin( a ) * Hh[ i ], Z[ i ] ) ); }
		rings.push( ring );

	}
	for ( let i = 0; i < 4; i ++ ) for ( let k = 0; k < 6; k ++ ) {

		const k2 = ( k + 1 ) % 6;
		g.quad( rings[ i ][ k ], rings[ i + 1 ][ k ], rings[ i + 1 ][ k2 ], rings[ i ][ k2 ] );

	}
	const a = put( 0, 0, - 0.33 ), b = put( 0, 0.2, - 0.56 ), c = put( 0, 0, - 0.47 ), d = put( 0, - 0.2, - 0.56 );
	g.tri( a, b, c );
	g.tri( a, c, d );
	return g.build();

}
