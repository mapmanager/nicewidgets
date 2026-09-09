import { n as e } from "./rolldown-runtime-DtPi1Y-2.js";
//#region ../../node_modules/@vue/shared/dist/shared.esm-bundler.js
// @__NO_SIDE_EFFECTS__
function t(e) {
	let t = /* @__PURE__ */ Object.create(null);
	for (let n of e.split(",")) t[n] = 1;
	return (e) => e in t;
}
var n = {}, r = [], i = () => {}, a = () => !1, o = (e) => e.charCodeAt(0) === 111 && e.charCodeAt(1) === 110 && (e.charCodeAt(2) > 122 || e.charCodeAt(2) < 97), s = (e) => e.startsWith("onUpdate:"), c = Object.assign, l = (e, t) => {
	let n = e.indexOf(t);
	n > -1 && e.splice(n, 1);
}, u = Object.prototype.hasOwnProperty, d = (e, t) => u.call(e, t), f = Array.isArray, p = (e) => S(e) === "[object Map]", m = (e) => S(e) === "[object Set]", h = (e) => S(e) === "[object Date]", g = (e) => typeof e == "function", _ = (e) => typeof e == "string", v = (e) => typeof e == "symbol", y = (e) => typeof e == "object" && !!e, b = (e) => (y(e) || g(e)) && g(e.then) && g(e.catch), x = Object.prototype.toString, S = (e) => x.call(e), C = (e) => S(e).slice(8, -1), ee = (e) => S(e) === "[object Object]", w = (e) => _(e) && e !== "NaN" && e[0] !== "-" && "" + parseInt(e, 10) === e, T = /* @__PURE__ */ t(",key,ref,ref_for,ref_key,onVnodeBeforeMount,onVnodeMounted,onVnodeBeforeUpdate,onVnodeUpdated,onVnodeBeforeUnmount,onVnodeUnmounted"), E = (e) => {
	let t = /* @__PURE__ */ Object.create(null);
	return ((n) => t[n] || (t[n] = e(n)));
}, te = /-\w/g, D = E((e) => e.replace(te, (e) => e.slice(1).toUpperCase())), ne = /\B([A-Z])/g, O = E((e) => e.replace(ne, "-$1").toLowerCase()), re = E((e) => e.charAt(0).toUpperCase() + e.slice(1)), ie = E((e) => e ? `on${re(e)}` : ""), k = (e, t) => !Object.is(e, t), A = (e, ...t) => {
	for (let n = 0; n < e.length; n++) e[n](...t);
}, ae = (e, t, n, r = !1) => {
	Object.defineProperty(e, t, {
		configurable: !0,
		enumerable: !1,
		writable: r,
		value: n
	});
}, oe = (e) => {
	let t = parseFloat(e);
	return isNaN(t) ? e : t;
}, j, se = () => j ||= typeof globalThis < "u" ? globalThis : typeof self < "u" ? self : typeof window < "u" ? window : typeof global < "u" ? global : {};
function ce(e) {
	if (f(e)) {
		let t = {};
		for (let n = 0; n < e.length; n++) {
			let r = e[n], i = _(r) ? de(r) : ce(r);
			if (i) for (let e in i) t[e] = i[e];
		}
		return t;
	}
	if (_(e) || y(e)) return e;
}
var le = /;(?![^(]*\))/g, ue = /:([^]+)/, M = /\/\*[^]*?\*\//g;
function de(e) {
	let t = {};
	return e.replace(M, "").split(le).forEach((e) => {
		if (e) {
			let n = e.split(ue);
			n.length > 1 && (t[n[0].trim()] = n[1].trim());
		}
	}), t;
}
function N(e) {
	let t = "";
	if (_(e)) t = e;
	else if (f(e)) for (let n = 0; n < e.length; n++) {
		let r = N(e[n]);
		r && (t += r + " ");
	}
	else if (y(e)) for (let n in e) e[n] && (t += n + " ");
	return t.trim();
}
var fe = "itemscope,allowfullscreen,formnovalidate,ismap,nomodule,novalidate,readonly", pe = /* @__PURE__ */ t(fe);
fe + "";
function me(e) {
	return !!e || e === "";
}
function he(e, t) {
	if (e.length !== t.length) return !1;
	let n = !0;
	for (let r = 0; n && r < e.length; r++) n = ge(e[r], t[r]);
	return n;
}
function ge(e, t) {
	if (e === t) return !0;
	let n = h(e), r = h(t);
	if (n || r) return n && r ? e.getTime() === t.getTime() : !1;
	if (n = v(e), r = v(t), n || r) return e === t;
	if (n = f(e), r = f(t), n || r) return n && r ? he(e, t) : !1;
	if (n = y(e), r = y(t), n || r) {
		if (!n || !r || Object.keys(e).length !== Object.keys(t).length) return !1;
		for (let n in e) {
			let r = e.hasOwnProperty(n), i = t.hasOwnProperty(n);
			if (r && !i || !r && i || !ge(e[n], t[n])) return !1;
		}
	}
	return String(e) === String(t);
}
function _e(e, t) {
	return e.findIndex((e) => ge(e, t));
}
var ve = (e) => !!(e && e.__v_isRef === !0), P = (e) => _(e) ? e : e == null ? "" : f(e) || y(e) && (e.toString === x || !g(e.toString)) ? ve(e) ? P(e.value) : JSON.stringify(e, ye, 2) : String(e), ye = (e, t) => ve(t) ? ye(e, t.value) : p(t) ? { [`Map(${t.size})`]: [...t.entries()].reduce((e, [t, n], r) => (e[be(t, r) + " =>"] = n, e), {}) } : m(t) ? { [`Set(${t.size})`]: [...t.values()].map((e) => be(e)) } : v(t) ? be(t) : y(t) && !f(t) && !ee(t) ? String(t) : t, be = (e, t = "") => v(e) ? `Symbol(${e.description ?? t})` : e, F, xe = class {
	constructor(e = !1) {
		this.detached = e, this._active = !0, this._on = 0, this.effects = [], this.cleanups = [], this._isPaused = !1, this._warnOnRun = !0, this.__v_skip = !0, !e && F && (F.active ? (this.parent = F, this.index = (F.scopes || (F.scopes = [])).push(this) - 1) : (this._active = !1, this._warnOnRun = !1));
	}
	get active() {
		return this._active;
	}
	pause() {
		if (this._active) {
			this._isPaused = !0;
			let e, t;
			if (this.scopes) {
				let n = this.scopes.slice();
				for (e = 0, t = n.length; e < t; e++) n[e].pause();
			}
			for (e = 0, t = this.effects.length; e < t; e++) this.effects[e].pause();
		}
	}
	resume() {
		if (this._active && this._isPaused) {
			this._isPaused = !1;
			let e, t;
			if (this.scopes) {
				let n = this.scopes.slice();
				for (e = 0, t = n.length; e < t; e++) n[e].resume();
			}
			let n = this.effects.slice();
			for (e = 0, t = n.length; e < t; e++) n[e].resume();
		}
	}
	run(e) {
		if (this._active) {
			let t = F;
			try {
				return F = this, e();
			} finally {
				F = t;
			}
		}
	}
	on() {
		++this._on === 1 && (this.prevScope = F, F = this);
	}
	off() {
		if (this._on > 0 && --this._on === 0) {
			if (F === this) F = this.prevScope;
			else {
				let e = F;
				for (; e;) {
					if (e.prevScope === this) {
						e.prevScope = this.prevScope;
						break;
					}
					e = e.prevScope;
				}
			}
			this.prevScope = void 0;
		}
	}
	stop(e) {
		if (this._active) {
			this._active = !1;
			let t, n;
			for (t = 0, n = this.effects.length; t < n; t++) this.effects[t].stop();
			for (this.effects.length = 0, t = 0, n = this.cleanups.length; t < n; t++) this.cleanups[t]();
			if (this.cleanups.length = 0, this.scopes) {
				let e = this.scopes.slice();
				for (t = 0, n = e.length; t < n; t++) e[t].stop(!0);
				this.scopes.length = 0;
			}
			if (!this.detached && this.parent && !e) {
				let e = this.parent.scopes.pop();
				e && e !== this && (this.parent.scopes[this.index] = e, e.index = this.index);
			}
			this.parent = void 0;
		}
	}
};
function Se() {
	return F;
}
var I, Ce = /* @__PURE__ */ new WeakSet(), we = class {
	constructor(e) {
		this.fn = e, this.deps = void 0, this.depsTail = void 0, this.flags = 5, this.next = void 0, this.cleanup = void 0, this.scheduler = void 0, F && (F.active ? F.effects.push(this) : this.flags &= -2);
	}
	pause() {
		this.flags |= 64;
	}
	resume() {
		this.flags & 64 && (this.flags &= -65, Ce.has(this) && (Ce.delete(this), this.trigger()));
	}
	notify() {
		this.flags & 2 && !(this.flags & 32) || this.flags & 8 || L(this);
	}
	run() {
		if (!(this.flags & 1)) return this.fn();
		this.flags |= 2, Be(this), Ae(this);
		let e = I, t = Ie;
		I = this, Ie = !0;
		try {
			return this.fn();
		} finally {
			je(this), I = e, Ie = t, this.flags &= -3;
		}
	}
	stop() {
		if (this.flags & 1) {
			for (let e = this.deps; e; e = e.nextDep) Pe(e);
			this.deps = this.depsTail = void 0, Be(this), this.onStop && this.onStop(), this.flags &= -2;
		}
	}
	trigger() {
		this.flags & 64 ? Ce.add(this) : this.scheduler ? this.scheduler() : this.runIfDirty();
	}
	runIfDirty() {
		Me(this) && this.run();
	}
	get dirty() {
		return Me(this);
	}
}, Te = 0, Ee, De;
function L(e, t = !1) {
	if (e.flags |= 8, t) {
		e.next = De, De = e;
		return;
	}
	e.next = Ee, Ee = e;
}
function Oe() {
	Te++;
}
function ke() {
	if (--Te > 0) return;
	if (De) {
		let e = De;
		for (De = void 0; e;) {
			let t = e.next;
			e.next = void 0, e.flags &= -9, e = t;
		}
	}
	let e;
	for (; Ee;) {
		let t = Ee;
		for (Ee = void 0; t;) {
			let n = t.next;
			if (t.next = void 0, t.flags &= -9, t.flags & 1) try {
				t.trigger();
			} catch (t) {
				e ||= t;
			}
			t = n;
		}
	}
	if (e) throw e;
}
function Ae(e) {
	for (let t = e.deps; t; t = t.nextDep) t.version = -1, t.prevActiveLink = t.dep.activeLink, t.dep.activeLink = t;
}
function je(e) {
	let t, n = e.depsTail, r = n;
	for (; r;) {
		let e = r.prevDep;
		r.version === -1 ? (r === n && (n = e), Pe(r), Fe(r)) : t = r, r.dep.activeLink = r.prevActiveLink, r.prevActiveLink = void 0, r = e;
	}
	e.deps = t, e.depsTail = n;
}
function Me(e) {
	for (let t = e.deps; t; t = t.nextDep) if (t.dep.version !== t.version || t.dep.computed && (Ne(t.dep.computed) || t.dep.version !== t.version)) return !0;
	return !!e._dirty;
}
function Ne(e) {
	if (e.flags & 4 && !(e.flags & 16) || (e.flags &= -17, e.globalVersion === Ve) || (e.globalVersion = Ve, !e.isSSR && e.flags & 128 && (!e.deps && !e._dirty || !Me(e)))) return;
	e.flags |= 2;
	let t = e.dep, n = I, r = Ie;
	I = e, Ie = !0;
	try {
		Ae(e);
		let n = e.fn(e._value);
		(t.version === 0 || k(n, e._value)) && (e.flags |= 128, e._value = n, t.version++);
	} catch (e) {
		throw t.version++, e;
	} finally {
		I = n, Ie = r, je(e), e.flags &= -3;
	}
}
function Pe(e, t = !1) {
	let { dep: n, prevSub: r, nextSub: i } = e;
	if (r && (r.nextSub = i, e.prevSub = void 0), i && (i.prevSub = r, e.nextSub = void 0), n.subs === e && (n.subs = r, !r && n.computed)) {
		n.computed.flags &= -5;
		for (let e = n.computed.deps; e; e = e.nextDep) Pe(e, !0);
	}
	!t && !--n.sc && n.map && n.map.delete(n.key);
}
function Fe(e) {
	let { prevDep: t, nextDep: n } = e;
	t && (t.nextDep = n, e.prevDep = void 0), n && (n.prevDep = t, e.nextDep = void 0);
}
var Ie = !0, Le = [];
function Re() {
	Le.push(Ie), Ie = !1;
}
function ze() {
	let e = Le.pop();
	Ie = e === void 0 || e;
}
function Be(e) {
	let { cleanup: t } = e;
	if (e.cleanup = void 0, t) {
		let e = I;
		I = void 0;
		try {
			t();
		} finally {
			I = e;
		}
	}
}
var Ve = 0, He = class {
	constructor(e, t) {
		this.sub = e, this.dep = t, this.version = t.version, this.nextDep = this.prevDep = this.nextSub = this.prevSub = this.prevActiveLink = void 0;
	}
}, Ue = class {
	constructor(e) {
		this.computed = e, this.version = 0, this.activeLink = void 0, this.subs = void 0, this.map = void 0, this.key = void 0, this.sc = 0, this.__v_skip = !0;
	}
	track(e) {
		if (!I || !Ie || I === this.computed) return;
		let t = this.activeLink;
		if (t === void 0 || t.sub !== I) t = this.activeLink = new He(I, this), I.deps ? (t.prevDep = I.depsTail, I.depsTail.nextDep = t, I.depsTail = t) : I.deps = I.depsTail = t, We(t);
		else if (t.version === -1 && (t.version = this.version, t.nextDep)) {
			let e = t.nextDep;
			e.prevDep = t.prevDep, t.prevDep && (t.prevDep.nextDep = e), t.prevDep = I.depsTail, t.nextDep = void 0, I.depsTail.nextDep = t, I.depsTail = t, I.deps === t && (I.deps = e);
		}
		return t;
	}
	trigger(e) {
		this.version++, Ve++, this.notify(e);
	}
	notify(e) {
		Oe();
		try {
			for (let e = this.subs; e; e = e.prevSub) e.sub.notify() && e.sub.dep.notify();
		} finally {
			ke();
		}
	}
};
function We(e) {
	if (e.dep.sc++, e.sub.flags & 4) {
		let t = e.dep.computed;
		if (t && !e.dep.subs) {
			t.flags |= 20;
			for (let e = t.deps; e; e = e.nextDep) We(e);
		}
		let n = e.dep.subs;
		n !== e && (e.prevSub = n, n && (n.nextSub = e)), e.dep.subs = e;
	}
}
var Ge = /* @__PURE__ */ new WeakMap(), Ke = /* @__PURE__ */ Symbol(""), qe = /* @__PURE__ */ Symbol(""), Je = /* @__PURE__ */ Symbol("");
function R(e, t, n) {
	if (Ie && I) {
		let t = Ge.get(e);
		t || Ge.set(e, t = /* @__PURE__ */ new Map());
		let r = t.get(n);
		r || (t.set(n, r = new Ue()), r.map = t, r.key = n), r.track();
	}
}
function Ye(e, t, n, r, i, a) {
	let o = Ge.get(e);
	if (!o) {
		Ve++;
		return;
	}
	let s = (e) => {
		e && e.trigger();
	};
	if (Oe(), t === "clear") o.forEach(s);
	else {
		let i = f(e), a = i && w(n);
		if (i && n === "length") {
			let e = Number(r);
			o.forEach((t, n) => {
				(n === "length" || n === Je || !v(n) && n >= e) && s(t);
			});
		} else switch ((n !== void 0 || o.has(void 0)) && s(o.get(n)), a && s(o.get(Je)), t) {
			case "add":
				i ? a && s(o.get("length")) : (s(o.get(Ke)), p(e) && s(o.get(qe)));
				break;
			case "delete":
				i || (s(o.get(Ke)), p(e) && s(o.get(qe)));
				break;
			case "set": p(e) && s(o.get(Ke));
		}
	}
	ke();
}
function Xe(e) {
	let t = /* @__PURE__ */ z(e);
	return t === e ? t : (R(t, "iterate", Je), /* @__PURE__ */ Ft(e) ? t : t.map(Rt));
}
function Ze(e) {
	return R(e = /* @__PURE__ */ z(e), "iterate", Je), e;
}
function Qe(e, t) {
	return /* @__PURE__ */ Pt(e) ? zt(/* @__PURE__ */ Nt(e) ? Rt(t) : t) : Rt(t);
}
var $e = {
	__proto__: null,
	[Symbol.iterator]() {
		return et(this, Symbol.iterator, (e) => Qe(this, e));
	},
	concat(...e) {
		return Xe(this).concat(...e.map((e) => f(e) ? Xe(e) : e));
	},
	entries() {
		return et(this, "entries", (e) => (e[1] = Qe(this, e[1]), e));
	},
	every(e, t) {
		return nt(this, "every", e, t, void 0, arguments);
	},
	filter(e, t) {
		return nt(this, "filter", e, t, (e) => e.map((e) => Qe(this, e)), arguments);
	},
	find(e, t) {
		return nt(this, "find", e, t, (e) => Qe(this, e), arguments);
	},
	findIndex(e, t) {
		return nt(this, "findIndex", e, t, void 0, arguments);
	},
	findLast(e, t) {
		return nt(this, "findLast", e, t, (e) => Qe(this, e), arguments);
	},
	findLastIndex(e, t) {
		return nt(this, "findLastIndex", e, t, void 0, arguments);
	},
	forEach(e, t) {
		return nt(this, "forEach", e, t, void 0, arguments);
	},
	includes(...e) {
		return it(this, "includes", e);
	},
	indexOf(...e) {
		return it(this, "indexOf", e);
	},
	join(e) {
		return Xe(this).join(e);
	},
	lastIndexOf(...e) {
		return it(this, "lastIndexOf", e);
	},
	map(e, t) {
		return nt(this, "map", e, t, void 0, arguments);
	},
	pop() {
		return at(this, "pop");
	},
	push(...e) {
		return at(this, "push", e);
	},
	reduce(e, ...t) {
		return rt(this, "reduce", e, t);
	},
	reduceRight(e, ...t) {
		return rt(this, "reduceRight", e, t);
	},
	shift() {
		return at(this, "shift");
	},
	some(e, t) {
		return nt(this, "some", e, t, void 0, arguments);
	},
	splice(...e) {
		return at(this, "splice", e);
	},
	toReversed() {
		return Xe(this).toReversed();
	},
	toSorted(e) {
		return Xe(this).toSorted(e);
	},
	toSpliced(...e) {
		return Xe(this).toSpliced(...e);
	},
	unshift(...e) {
		return at(this, "unshift", e);
	},
	values() {
		return et(this, "values", (e) => Qe(this, e));
	}
};
function et(e, t, n) {
	let r = Ze(e), i = r[t]();
	return r !== e && !/* @__PURE__ */ Ft(e) && (i._next = i.next, i.next = () => {
		let e = i._next();
		return e.done || (e.value = n(e.value)), e;
	}), i;
}
var tt = Array.prototype;
function nt(e, t, n, r, i, a) {
	let o = Ze(e), s = o !== e && !/* @__PURE__ */ Ft(e), c = o[t];
	if (c !== tt[t]) {
		let t = c.apply(e, a);
		return s ? Rt(t) : t;
	}
	let l = n;
	o !== e && (s ? l = function(t, r) {
		return n.call(this, Qe(e, t), r, e);
	} : n.length > 2 && (l = function(t, r) {
		return n.call(this, t, r, e);
	}));
	let u = c.call(o, l, r);
	return s && i ? i(u) : u;
}
function rt(e, t, n, r) {
	let i = Ze(e), a = i !== e && !/* @__PURE__ */ Ft(e), o = n, s = !1;
	i !== e && (a ? (s = r.length === 0, o = function(t, r, i) {
		return s && (s = !1, t = Qe(e, t)), n.call(this, t, Qe(e, r), i, e);
	}) : n.length > 3 && (o = function(t, r, i) {
		return n.call(this, t, r, i, e);
	}));
	let c = i[t](o, ...r);
	return s ? Qe(e, c) : c;
}
function it(e, t, n) {
	let r = /* @__PURE__ */ z(e);
	R(r, "iterate", Je);
	let i = r[t](...n);
	return (i === -1 || i === !1) && /* @__PURE__ */ It(n[0]) ? (n[0] = /* @__PURE__ */ z(n[0]), r[t](...n)) : i;
}
function at(e, t, n = []) {
	Re(), Oe();
	let r = (/* @__PURE__ */ z(e))[t].apply(e, n);
	return ke(), ze(), r;
}
var ot = /* @__PURE__ */ t("__proto__,__v_isRef,__isVue"), st = new Set(/* @__PURE__ */ Object.getOwnPropertyNames(Symbol).filter((e) => e !== "arguments" && e !== "caller").map((e) => Symbol[e]).filter(v));
function ct(e) {
	v(e) || (e = String(e));
	let t = /* @__PURE__ */ z(this);
	return R(t, "has", e), t.hasOwnProperty(e);
}
var lt = class {
	constructor(e = !1, t = !1) {
		this._isReadonly = e, this._isShallow = t;
	}
	get(e, t, n) {
		if (t === "__v_skip") return e.__v_skip;
		let r = this._isReadonly, i = this._isShallow;
		if (t === "__v_isReactive") return !r;
		if (t === "__v_isReadonly") return r;
		if (t === "__v_isShallow") return i;
		if (t === "__v_raw") return n === (r ? i ? Dt : Et : i ? Tt : wt).get(e) || Object.getPrototypeOf(e) === Object.getPrototypeOf(n) ? e : void 0;
		let a = f(e);
		if (!r) {
			let e;
			if (a && (e = $e[t])) return e;
			if (t === "hasOwnProperty") return ct;
		}
		let o = Reflect.get(e, t, /* @__PURE__ */ B(e) ? e : n);
		if ((v(t) ? st.has(t) : ot(t)) || (r || R(e, "get", t), i)) return o;
		if (/* @__PURE__ */ B(o)) {
			let e = a && w(t) ? o : o.value;
			return r && y(e) ? /* @__PURE__ */ jt(e) : e;
		}
		return y(o) ? r ? /* @__PURE__ */ jt(o) : /* @__PURE__ */ kt(o) : o;
	}
}, ut = class extends lt {
	constructor(e = !1) {
		super(!1, e);
	}
	set(e, t, n, r) {
		let i = e[t], a = f(e) && w(t);
		if (!this._isShallow) {
			let e = /* @__PURE__ */ Pt(i);
			if (!/* @__PURE__ */ Ft(n) && !/* @__PURE__ */ Pt(n) && (i = /* @__PURE__ */ z(i), n = /* @__PURE__ */ z(n)), !a && /* @__PURE__ */ B(i) && !/* @__PURE__ */ B(n)) return e || (i.value = n), !0;
		}
		let o = a ? Number(t) < e.length : d(e, t), s = Reflect.set(e, t, n, /* @__PURE__ */ B(e) ? e : r);
		return e === /* @__PURE__ */ z(r) && s && (o ? k(n, i) && Ye(e, "set", t, n, i) : Ye(e, "add", t, n)), s;
	}
	deleteProperty(e, t) {
		let n = d(e, t), r = e[t], i = Reflect.deleteProperty(e, t);
		return i && n && Ye(e, "delete", t, void 0, r), i;
	}
	has(e, t) {
		let n = Reflect.has(e, t);
		return (!v(t) || !st.has(t)) && R(e, "has", t), n;
	}
	ownKeys(e) {
		return R(e, "iterate", f(e) ? "length" : Ke), Reflect.ownKeys(e);
	}
}, dt = class extends lt {
	constructor(e = !1) {
		super(!0, e);
	}
	set(e, t) {
		return !0;
	}
	deleteProperty(e, t) {
		return !0;
	}
}, ft = /* @__PURE__ */ new ut(), pt = /* @__PURE__ */ new dt(), mt = /* @__PURE__ */ new ut(!0), ht = (e) => e, gt = (e) => Reflect.getPrototypeOf(e);
function _t(e, t, n) {
	return function(...r) {
		let i = this.__v_raw, a = /* @__PURE__ */ z(i), o = p(a), s = e === "entries" || e === Symbol.iterator && o, l = e === "keys" && o, u = i[e](...r), d = n ? ht : t ? zt : Rt;
		return !t && R(a, "iterate", l ? qe : Ke), c(Object.create(u), { next() {
			let { value: e, done: t } = u.next();
			return t ? {
				value: e,
				done: t
			} : {
				value: s ? [d(e[0]), d(e[1])] : d(e),
				done: t
			};
		} });
	};
}
function vt(e) {
	return function(...t) {
		return e === "delete" ? !1 : e === "clear" ? void 0 : this;
	};
}
function yt(e, t) {
	let n = {
		get(n) {
			let r = this.__v_raw, i = /* @__PURE__ */ z(r), a = /* @__PURE__ */ z(n);
			e || (k(n, a) && R(i, "get", n), R(i, "get", a));
			let { has: o } = gt(i), s = t ? ht : e ? zt : Rt;
			if (o.call(i, n)) return s(r.get(n));
			if (o.call(i, a)) return s(r.get(a));
			r !== i && r.get(n);
		},
		get size() {
			let t = this.__v_raw;
			return !e && R(/* @__PURE__ */ z(t), "iterate", Ke), t.size;
		},
		has(t) {
			let n = this.__v_raw, r = /* @__PURE__ */ z(n), i = /* @__PURE__ */ z(t);
			return e || (k(t, i) && R(r, "has", t), R(r, "has", i)), t === i ? n.has(t) : n.has(t) || n.has(i);
		},
		forEach(n, r) {
			let i = this, a = i.__v_raw, o = /* @__PURE__ */ z(a), s = t ? ht : e ? zt : Rt;
			return !e && R(o, "iterate", Ke), a.forEach((e, t) => n.call(r, s(e), s(t), i));
		}
	};
	return c(n, e ? {
		add: vt("add"),
		set: vt("set"),
		delete: vt("delete"),
		clear: vt("clear")
	} : {
		add(e) {
			let n = /* @__PURE__ */ z(this), r = gt(n), i = /* @__PURE__ */ z(e), a = !t && !/* @__PURE__ */ Ft(e) && !/* @__PURE__ */ Pt(e) ? i : e;
			return r.has.call(n, a) || k(e, a) && r.has.call(n, e) || k(i, a) && r.has.call(n, i) || (n.add(a), Ye(n, "add", a, a)), this;
		},
		set(e, n) {
			!t && !/* @__PURE__ */ Ft(n) && !/* @__PURE__ */ Pt(n) && (n = /* @__PURE__ */ z(n));
			let r = /* @__PURE__ */ z(this), { has: i, get: a } = gt(r), o = i.call(r, e);
			o ||= (e = /* @__PURE__ */ z(e), i.call(r, e));
			let s = a.call(r, e);
			return r.set(e, n), o ? k(n, s) && Ye(r, "set", e, n, s) : Ye(r, "add", e, n), this;
		},
		delete(e) {
			let t = /* @__PURE__ */ z(this), { has: n, get: r } = gt(t), i = n.call(t, e);
			i ||= (e = /* @__PURE__ */ z(e), n.call(t, e));
			let a = r ? r.call(t, e) : void 0, o = t.delete(e);
			return i && Ye(t, "delete", e, void 0, a), o;
		},
		clear() {
			let e = /* @__PURE__ */ z(this), t = e.size !== 0, n = e.clear();
			return t && Ye(e, "clear", void 0, void 0, void 0), n;
		}
	}), [
		"keys",
		"values",
		"entries",
		Symbol.iterator
	].forEach((r) => {
		n[r] = _t(r, e, t);
	}), n;
}
function bt(e, t) {
	let n = yt(e, t);
	return (t, r, i) => r === "__v_isReactive" ? !e : r === "__v_isReadonly" ? e : r === "__v_raw" ? t : Reflect.get(d(n, r) && r in t ? n : t, r, i);
}
var xt = { get: /* @__PURE__ */ bt(!1, !1) }, St = { get: /* @__PURE__ */ bt(!1, !0) }, Ct = { get: /* @__PURE__ */ bt(!0, !1) }, wt = /* @__PURE__ */ new WeakMap(), Tt = /* @__PURE__ */ new WeakMap(), Et = /* @__PURE__ */ new WeakMap(), Dt = /* @__PURE__ */ new WeakMap();
function Ot(e) {
	switch (e) {
		case "Object":
		case "Array": return 1;
		case "Map":
		case "Set":
		case "WeakMap":
		case "WeakSet": return 2;
		default: return 0;
	}
}
// @__NO_SIDE_EFFECTS__
function kt(e) {
	return /* @__PURE__ */ Pt(e) ? e : Mt(e, !1, ft, xt, wt);
}
// @__NO_SIDE_EFFECTS__
function At(e) {
	return Mt(e, !1, mt, St, Tt);
}
// @__NO_SIDE_EFFECTS__
function jt(e) {
	return Mt(e, !0, pt, Ct, Et);
}
function Mt(e, t, n, r, i) {
	if (!y(e) || e.__v_raw && !(t && e.__v_isReactive) || e.__v_skip || !Object.isExtensible(e)) return e;
	let a = i.get(e);
	if (a) return a;
	let o = Ot(C(e));
	if (o === 0) return e;
	let s = new Proxy(e, o === 2 ? r : n);
	return i.set(e, s), s;
}
// @__NO_SIDE_EFFECTS__
function Nt(e) {
	return /* @__PURE__ */ Pt(e) ? /* @__PURE__ */ Nt(e.__v_raw) : !!(e && e.__v_isReactive);
}
// @__NO_SIDE_EFFECTS__
function Pt(e) {
	return !!(e && e.__v_isReadonly);
}
// @__NO_SIDE_EFFECTS__
function Ft(e) {
	return !!(e && e.__v_isShallow);
}
// @__NO_SIDE_EFFECTS__
function It(e) {
	return e ? !!e.__v_raw : !1;
}
// @__NO_SIDE_EFFECTS__
function z(e) {
	let t = e && e.__v_raw;
	return t ? /* @__PURE__ */ z(t) : e;
}
function Lt(e) {
	return !d(e, "__v_skip") && Object.isExtensible(e) && ae(e, "__v_skip", !0), e;
}
var Rt = (e) => y(e) ? /* @__PURE__ */ kt(e) : e, zt = (e) => y(e) ? /* @__PURE__ */ jt(e) : e;
// @__NO_SIDE_EFFECTS__
function B(e) {
	return e ? e.__v_isRef === !0 : !1;
}
// @__NO_SIDE_EFFECTS__
function V(e) {
	return Vt(e, !1);
}
// @__NO_SIDE_EFFECTS__
function Bt(e) {
	return Vt(e, !0);
}
function Vt(e, t) {
	return /* @__PURE__ */ B(e) ? e : new Ht(e, t);
}
var Ht = class {
	constructor(e, t) {
		this.dep = new Ue(), this.__v_isRef = !0, this.__v_isShallow = !1, this._rawValue = t ? e : /* @__PURE__ */ z(e), this._value = t ? e : Rt(e), this.__v_isShallow = t;
	}
	get value() {
		return this.dep.track(), this._value;
	}
	set value(e) {
		let t = this._rawValue, n = this.__v_isShallow || /* @__PURE__ */ Ft(e) || /* @__PURE__ */ Pt(e);
		e = n ? e : /* @__PURE__ */ z(e), k(e, t) && (this._rawValue = e, this._value = n ? e : Rt(e), this.dep.trigger());
	}
};
function Ut(e) {
	return /* @__PURE__ */ B(e) ? e.value : e;
}
var Wt = {
	get: (e, t, n) => t === "__v_raw" ? e : Ut(Reflect.get(e, t, n)),
	set: (e, t, n, r) => {
		let i = e[t];
		return /* @__PURE__ */ B(i) && !/* @__PURE__ */ B(n) ? (i.value = n, !0) : Reflect.set(e, t, n, r);
	}
};
function Gt(e) {
	return /* @__PURE__ */ Nt(e) ? e : new Proxy(e, Wt);
}
var Kt = class {
	constructor(e, t, n) {
		this.fn = e, this.setter = t, this._value = void 0, this.dep = new Ue(this), this.__v_isRef = !0, this.deps = void 0, this.depsTail = void 0, this.flags = 16, this.globalVersion = Ve - 1, this.next = void 0, this.effect = this, this.__v_isReadonly = !t, this.isSSR = n;
	}
	notify() {
		if (this.flags |= 16, !(this.flags & 8) && I !== this) return L(this, !0), !0;
	}
	get value() {
		let e = this.dep.track();
		return Ne(this), e && (e.version = this.dep.version), this._value;
	}
	set value(e) {
		this.setter && this.setter(e);
	}
};
// @__NO_SIDE_EFFECTS__
function qt(e, t, n = !1) {
	let r, i;
	return g(e) ? r = e : (r = e.get, i = e.set), new Kt(r, i, n);
}
var Jt = {}, Yt = /* @__PURE__ */ new WeakMap(), Xt = void 0;
function Zt(e, t = !1, n = Xt) {
	if (n) {
		let t = Yt.get(n);
		t || Yt.set(n, t = []), t.push(e);
	}
}
function Qt(e, t, r = n) {
	let { immediate: a, deep: o, once: s, scheduler: c, augmentJob: u, call: d } = r, p = (e) => o ? e : /* @__PURE__ */ Ft(e) || o === !1 || o === 0 ? $t(e, 1) : $t(e), m, h, _, v, y = !1, b = !1;
	if (/* @__PURE__ */ B(e) ? (h = () => e.value, y = /* @__PURE__ */ Ft(e)) : /* @__PURE__ */ Nt(e) ? (h = () => p(e), y = !0) : f(e) ? (b = !0, y = e.some((e) => /* @__PURE__ */ Nt(e) || /* @__PURE__ */ Ft(e)), h = () => e.map((e) => {
		if (/* @__PURE__ */ B(e)) return e.value;
		if (/* @__PURE__ */ Nt(e)) return p(e);
		if (g(e)) return d ? d(e, 2) : e();
	})) : h = g(e) ? t ? d ? () => d(e, 2) : e : () => {
		if (_) {
			Re();
			try {
				_();
			} finally {
				ze();
			}
		}
		let t = Xt;
		Xt = m;
		try {
			return d ? d(e, 3, [v]) : e(v);
		} finally {
			Xt = t;
		}
	} : i, t && o) {
		let e = h, t = o === !0 ? Infinity : o;
		h = () => $t(e(), t);
	}
	let x = Se(), S = () => {
		m.stop(), x && x.active && l(x.effects, m);
	};
	if (s && t) {
		let e = t;
		t = (...t) => {
			let n = e(...t);
			return S(), n;
		};
	}
	let C = b ? Array(e.length).fill(Jt) : Jt, ee = (e) => {
		if (!(!(m.flags & 1) || !m.dirty && !e)) {
			if (t) {
				let n = m.run();
				if (e || o || y || (b ? n.some((e, t) => k(e, C[t])) : k(n, C))) {
					_ && _();
					let e = Xt;
					Xt = m;
					try {
						let e = [
							n,
							C === Jt ? void 0 : b && C[0] === Jt ? [] : C,
							v
						];
						C = n, d ? d(t, 3, e) : t(...e);
					} finally {
						Xt = e;
					}
				}
			} else m.run();
		}
	};
	return u && u(ee), m = new we(h), m.scheduler = c ? () => c(ee, !1) : ee, v = (e) => Zt(e, !1, m), _ = m.onStop = () => {
		let e = Yt.get(m);
		if (e) {
			if (d) d(e, 4);
			else for (let t of e) t();
			Yt.delete(m);
		}
	}, t ? a ? ee(!0) : C = m.run() : c ? c(ee.bind(null, !0), !0) : m.run(), S.pause = m.pause.bind(m), S.resume = m.resume.bind(m), S.stop = S, S;
}
function $t(e, t = Infinity, n) {
	if (t <= 0 || !y(e) || e.__v_skip || (n ||= /* @__PURE__ */ new Map(), (n.get(e) || 0) >= t)) return e;
	if (n.set(e, t), t--, /* @__PURE__ */ B(e)) $t(e.value, t, n);
	else if (f(e)) for (let r = 0; r < e.length; r++) $t(e[r], t, n);
	else if (m(e) || p(e)) e.forEach((e) => {
		$t(e, t, n);
	});
	else if (ee(e)) {
		for (let r in e) $t(e[r], t, n);
		for (let r of Object.getOwnPropertySymbols(e)) Object.prototype.propertyIsEnumerable.call(e, r) && $t(e[r], t, n);
	}
	return e;
}
//#endregion
//#region ../../node_modules/@vue/runtime-core/dist/runtime-core.esm-bundler.js
function en(e, t, n, r) {
	try {
		return r ? e(...r) : e();
	} catch (e) {
		nn(e, t, n);
	}
}
function tn(e, t, n, r) {
	if (g(e)) {
		let i = en(e, t, n, r);
		return i && b(i) && i.catch((e) => {
			nn(e, t, n);
		}), i;
	}
	if (f(e)) {
		let i = [];
		for (let a = 0; a < e.length; a++) i.push(tn(e[a], t, n, r));
		return i;
	}
}
function nn(e, t, r, i = !0) {
	let a = t ? t.vnode : null, { errorHandler: o, throwUnhandledErrorInProduction: s } = t && t.appContext.config || n;
	if (t) {
		let n = t.parent, i = t.proxy, a = `https://vuejs.org/error-reference/#runtime-${r}`;
		for (; n;) {
			let t = n.ec;
			if (t) {
				for (let n = 0; n < t.length; n++) if (t[n](e, i, a) === !1) return;
			}
			n = n.parent;
		}
		if (o) {
			Re(), en(o, null, 10, [
				e,
				i,
				a
			]), ze();
			return;
		}
	}
	rn(e, r, a, i, s);
}
function rn(e, t, n, r = !0, i = !1) {
	if (i) throw e;
	console.error(e);
}
var H = [], an = -1, on = [], sn = null, cn = 0, ln = /* @__PURE__ */ Promise.resolve(), un = null;
function dn(e) {
	let t = un || ln;
	return e ? t.then(this ? e.bind(this) : e) : t;
}
function fn(e) {
	let t = an + 1, n = H.length;
	for (; t < n;) {
		let r = t + n >>> 1, i = H[r], a = vn(i);
		a < e || a === e && i.flags & 2 ? t = r + 1 : n = r;
	}
	return t;
}
function pn(e) {
	if (!(e.flags & 1)) {
		let t = vn(e), n = H[H.length - 1];
		!n || !(e.flags & 2) && t >= vn(n) ? H.push(e) : H.splice(fn(t), 0, e), e.flags |= 1, mn();
	}
}
function mn() {
	un ||= ln.then(yn);
}
function hn(e) {
	if (!f(e)) sn && e.id === -1 ? sn.splice(cn + 1, 0, e) : e.flags & 1 || (on.push(e), e.flags |= 1);
	else for (let t = 0; t < e.length; t++) on.push(e[t]);
	mn();
}
function gn(e, t, n = an + 1) {
	for (; n < H.length; n++) {
		let t = H[n];
		if (t && t.flags & 2) {
			if (e && t.id !== e.uid) continue;
			H.splice(n, 1), n--, t.flags & 4 && (t.flags &= -2), t(), t.flags & 4 || (t.flags &= -2);
		}
	}
}
function _n(e) {
	if (on.length) {
		let e = [...new Set(on)].sort((e, t) => vn(e) - vn(t));
		if (on.length = 0, sn) {
			for (let t = 0; t < e.length; t++) sn.push(e[t]);
			return;
		}
		for (sn = e, cn = 0; cn < sn.length; cn++) {
			let e = sn[cn];
			e.flags & 4 && (e.flags &= -2), e.flags & 8 || e(), e.flags &= -2;
		}
		sn = null, cn = 0;
	}
}
var vn = (e) => e.id == null ? e.flags & 2 ? -1 : Infinity : e.id;
function yn(e) {
	try {
		for (an = 0; an < H.length; an++) {
			let e = H[an];
			e && !(e.flags & 8) && (e.flags & 4 && (e.flags &= -2), en(e, e.i, e.i ? 15 : 14), e.flags & 4 || (e.flags &= -2));
		}
	} finally {
		for (; an < H.length; an++) {
			let e = H[an];
			e && (e.flags &= -2);
		}
		an = -1, H.length = 0, _n(e), un = null, (H.length || on.length) && yn(e);
	}
}
var bn = null, xn = null;
function Sn(e) {
	let t = bn;
	return bn = e, xn = e && e.type.__scopeId || null, t;
}
function Cn(e, t = bn, n) {
	if (!t || e._n) return e;
	let r = (...n) => {
		r._d && Ai(-1);
		let i = Sn(t), a = Ei.length, o;
		try {
			o = e(...n);
		} finally {
			for (let e = Ei.length; e > a; e--) Oi();
			Sn(i), r._d && Ai(1);
		}
		return o;
	};
	return r._n = !0, r._c = !0, r._d = !0, r;
}
function wn(e, t) {
	if (bn === null) return e;
	let r = la(bn), i = e.dirs ||= [];
	for (let e = 0; e < t.length; e++) {
		let [a, o, s, c = n] = t[e];
		a && (g(a) && (a = {
			mounted: a,
			updated: a
		}), a.deep && $t(o), i.push({
			dir: a,
			instance: r,
			value: o,
			oldValue: void 0,
			arg: s,
			modifiers: c
		}));
	}
	return e;
}
function Tn(e, t, n, r) {
	let i = e.dirs, a = t && t.dirs;
	for (let o = 0; o < i.length; o++) {
		let s = i[o];
		a && (s.oldValue = a[o].value);
		let c = s.dir[r];
		c && (Re(), tn(c, n, 8, [
			e.el,
			s,
			e,
			t
		]), ze());
	}
}
function En(e, t) {
	if (Z) {
		let n = Z.provides, r = Z.parent && Z.parent.provides;
		r === n && (n = Z.provides = Object.create(r)), n[e] = t;
	}
}
function Dn(e, t, n = !1) {
	let r = Xi();
	if (r || Pr) {
		let i = Pr ? Pr._context.provides : r ? r.parent == null || r.ce ? r.vnode.appContext && r.vnode.appContext.provides : r.parent.provides : void 0;
		if (i && e in i) return i[e];
		if (arguments.length > 1) return n && g(t) ? t.call(r && r.proxy) : t;
	}
}
var On = /* @__PURE__ */ Symbol.for("v-scx"), kn = () => Dn(On);
function An(e, t, n) {
	return jn(e, t, n);
}
function jn(e, t, r = n) {
	let { immediate: a, deep: o, flush: s, once: l } = r, u = c({}, r), d = t && a || !t && s !== "post", f;
	if (na) {
		if (s === "sync") {
			let e = kn();
			f = e.__watcherHandles ||= [];
		} else if (!d) {
			let e = () => {};
			return e.stop = i, e.resume = i, e.pause = i, e;
		}
	}
	let p = Z;
	u.call = (e, t, n) => tn(e, p, t, n);
	let m = !1;
	s === "post" ? u.scheduler = (e) => {
		W(e, p && p.suspense);
	} : s !== "sync" && (m = !0, u.scheduler = (e, t) => {
		t ? e() : pn(e);
	}), u.augmentJob = (e) => {
		t && (e.flags |= 4), m && (e.flags |= 2, p && (e.id = p.uid, e.i = p));
	};
	let h = Qt(e, t, u);
	return na && (f ? f.push(h) : d && h()), h;
}
function Mn(e, t, n) {
	let r = this.proxy, i = _(e) ? e.includes(".") ? Nn(r, e) : () => r[e] : e.bind(r, r), a;
	g(t) ? a = t : (a = t.handler, n = t);
	let o = $i(this), s = jn(i, a.bind(r), n);
	return o(), s;
}
function Nn(e, t) {
	let n = t.split(".");
	return () => {
		let t = e;
		for (let e = 0; e < n.length && t; e++) t = t[n[e]];
		return t;
	};
}
var Pn = /* @__PURE__ */ Symbol("_vte"), Fn = (e) => e.__isTeleport, In = /* @__PURE__ */ Symbol("_leaveCb");
function Ln(e) {
	let t = e[0];
	if (e.length > 1) {
		for (let n of e) if (n.type !== wi) {
			t = n;
			break;
		}
	}
	return t;
}
function Rn(e) {
	if (!qn(e)) return Fn(e.type) && e.children ? Ln(e.children) : e;
	if (e.component) return e.component.subTree;
	let { shapeFlag: t, children: n } = e;
	if (n) {
		if (t & 16) return n[0];
		if (t & 32 && g(n.default)) return n.default();
	}
}
function zn(e, t) {
	if (e.shapeFlag & 6 && e.component) {
		e.transition = t;
		let n = e.component.subTree;
		zn(Fn(n.type) && Rn(n) || n, t);
	} else e.shapeFlag & 128 ? (e.ssContent.transition = t.clone(e.ssContent), e.ssFallback.transition = t.clone(e.ssFallback)) : e.transition = t;
}
// @__NO_SIDE_EFFECTS__
function Bn(e, t) {
	return g(e) ? /* @__PURE__ */ c({ name: e.name }, t, { setup: e }) : e;
}
function Vn(e) {
	e.ids = [
		e.ids[0] + e.ids[2]++ + "-",
		0,
		0
	];
}
function Hn(e, t) {
	let n;
	return !!((n = Object.getOwnPropertyDescriptor(e, t)) && !n.configurable);
}
var Un = /* @__PURE__ */ new WeakMap();
function Wn(e, t, r, i, o = !1) {
	if (f(e)) {
		e.forEach((e, n) => Wn(e, t && (f(t) ? t[n] : t), r, i, o));
		return;
	}
	if (Kn(i) && !o) {
		i.shapeFlag & 512 && i.type.__asyncResolved && i.component.subTree.component && Wn(e, t, r, i.component.subTree);
		return;
	}
	let s = i.shapeFlag & 4 ? la(i.component) : i.el, c = o ? null : s, { i: u, r: p } = e, m = t && t.r, h = u.refs === n ? u.refs = {} : u.refs, v = u.setupState, y = /* @__PURE__ */ z(v), b = v === n ? a : (e) => !Hn(h, e) && d(y, e), x = (e, t) => !(t && Hn(h, t));
	if (m != null && m !== p) {
		if (Gn(t), _(m)) h[m] = null, b(m) && (v[m] = null);
		else if (/* @__PURE__ */ B(m)) {
			let e = t;
			x(m, e.k) && (m.value = null), e.k && (h[e.k] = null);
		}
	}
	if (g(p)) en(p, u, 12, [c, h]);
	else {
		let t = _(p), n = /* @__PURE__ */ B(p);
		if (t || n) {
			let i = () => {
				if (e.f) {
					let n = t ? b(p) ? v[p] : h[p] : x(p) || !e.k ? p.value : h[e.k];
					if (o) f(n) && l(n, s);
					else if (f(n)) n.includes(s) || n.push(s);
					else if (t) h[p] = [s], b(p) && (v[p] = h[p]);
					else {
						let t = [s];
						x(p, e.k) && (p.value = t), e.k && (h[e.k] = t);
					}
				} else t ? (h[p] = c, b(p) && (v[p] = c)) : n && (x(p, e.k) && (p.value = c), e.k && (h[e.k] = c));
			};
			if (c) {
				let t = () => {
					i(), Un.delete(e);
				};
				t.id = -1, Un.set(e, t), W(t, r);
			} else Gn(e), i();
		}
	}
}
function Gn(e) {
	let t = Un.get(e);
	t && (t.flags |= 8, Un.delete(e));
}
se().requestIdleCallback, se().cancelIdleCallback;
var Kn = (e) => !!e.type.__asyncLoader, qn = (e) => e.type.__isKeepAlive;
function Jn(e, t) {
	Xn(e, "a", t);
}
function Yn(e, t) {
	Xn(e, "da", t);
}
function Xn(e, t, n = Z) {
	let r = e.__wdc ||= () => {
		let t = n;
		for (; t;) {
			if (t.isDeactivated) return;
			t = t.parent;
		}
		return e();
	};
	if (Qn(t, r, n), n) {
		let e = n.parent;
		for (; e && e.parent;) qn(e.parent.vnode) && Zn(r, t, n, e), e = e.parent;
	}
}
function Zn(e, t, n, r) {
	let i = Qn(t, e, r, !0);
	ar(() => {
		l(r[t], i);
	}, n);
}
function Qn(e, t, n = Z, r = !1) {
	if (n) {
		let i = n[e] || (n[e] = []), a = t.__weh ||= (...r) => {
			Re();
			let i = $i(n), a = tn(t, n, e, r);
			return i(), ze(), a;
		};
		return r ? i.unshift(a) : i.push(a), a;
	}
}
var $n = (e) => (t, n = Z) => {
	(!na || e === "sp") && Qn(e, (...e) => t(...e), n);
}, er = $n("bm"), tr = $n("m"), nr = $n("bu"), rr = $n("u"), ir = $n("bum"), ar = $n("um"), or = $n("sp"), sr = $n("rtg"), cr = $n("rtc");
function lr(e, t = Z) {
	Qn("ec", e, t);
}
var ur = /* @__PURE__ */ Symbol.for("v-ndc");
function dr(e, t, n, r) {
	let i, a = n && n[r], o = f(e);
	if (o || _(e)) {
		let n = o && /* @__PURE__ */ Nt(e), r = !1, s = !1;
		n && (r = !/* @__PURE__ */ Ft(e), s = /* @__PURE__ */ Pt(e), e = Ze(e)), i = Array(e.length);
		for (let n = 0, o = e.length; n < o; n++) i[n] = t(r ? s ? zt(Rt(e[n])) : Rt(e[n]) : e[n], n, void 0, a && a[n]);
	} else if (typeof e == "number") {
		i = Array(e);
		for (let n = 0; n < e; n++) i[n] = t(n + 1, n, void 0, a && a[n]);
	} else if (y(e)) {
		if (e[Symbol.iterator]) i = Array.from(e, (e, n) => t(e, n, void 0, a && a[n]));
		else {
			let n = Object.keys(e);
			i = Array(n.length);
			for (let r = 0, o = n.length; r < o; r++) {
				let o = n[r];
				i[r] = t(e[o], o, r, a && a[r]);
			}
		}
	} else i = [];
	return n && (n[r] = i), i;
}
var fr = (e) => e ? ta(e) ? la(e) : fr(e.parent) : null, pr = /* @__PURE__ */ c(/* @__PURE__ */ Object.create(null), {
	$: (e) => e,
	$el: (e) => e.vnode.el,
	$data: (e) => e.data,
	$props: (e) => e.props,
	$attrs: (e) => e.attrs,
	$slots: (e) => e.slots,
	$refs: (e) => e.refs,
	$parent: (e) => fr(e.parent),
	$root: (e) => fr(e.root),
	$host: (e) => e.ce,
	$emit: (e) => e.emit,
	$options: (e) => Sr(e),
	$forceUpdate: (e) => e.f ||= () => {
		pn(e.update);
	},
	$nextTick: (e) => e.n ||= dn.bind(e.proxy),
	$watch: (e) => Mn.bind(e)
}), mr = (e, t) => e !== n && !e.__isScriptSetup && d(e, t), hr = {
	get({ _: e }, t) {
		if (t === "__v_skip") return !0;
		let { ctx: r, setupState: i, data: a, props: o, accessCache: s, type: c, appContext: l } = e;
		if (t[0] !== "$") {
			let e = s[t];
			if (e !== void 0) switch (e) {
				case 1: return i[t];
				case 2: return a[t];
				case 4: return r[t];
				case 3: return o[t];
			}
			else if (mr(i, t)) return s[t] = 1, i[t];
			else if (a !== n && d(a, t)) return s[t] = 2, a[t];
			else if (d(o, t)) return s[t] = 3, o[t];
			else if (r !== n && d(r, t)) return s[t] = 4, r[t];
			else _r && (s[t] = 0);
		}
		let u = pr[t], f, p;
		if (u) return t === "$attrs" && R(e.attrs, "get", ""), u(e);
		if ((f = c.__cssModules) && (f = f[t])) return f;
		if (r !== n && d(r, t)) return s[t] = 4, r[t];
		if (p = l.config.globalProperties, d(p, t)) return p[t];
	},
	set({ _: e }, t, r) {
		let { data: i, setupState: a, ctx: o } = e;
		return mr(a, t) ? (a[t] = r, !0) : i !== n && d(i, t) ? (i[t] = r, !0) : d(e.props, t) || t[0] === "$" && t.slice(1) in e ? !1 : (o[t] = r, !0);
	},
	has({ _: { data: e, setupState: t, accessCache: r, ctx: i, appContext: a, props: o, type: s } }, c) {
		let l;
		return !!(r[c] || e !== n && c[0] !== "$" && d(e, c) || mr(t, c) || d(o, c) || d(i, c) || d(pr, c) || d(a.config.globalProperties, c) || (l = s.__cssModules) && l[c]);
	},
	defineProperty(e, t, n) {
		return n.get == null ? d(n, "value") && this.set(e, t, n.value, null) : e._.accessCache[t] = 0, Reflect.defineProperty(e, t, n);
	}
};
function gr(e) {
	return f(e) ? e.reduce((e, t) => (e[t] = null, e), {}) : e;
}
var _r = !0;
function vr(e) {
	let t = Sr(e), n = e.proxy, r = e.ctx;
	_r = !1, t.beforeCreate && br(t.beforeCreate, e, "bc");
	let { data: a, computed: o, methods: s, watch: c, provide: l, inject: u, created: d, beforeMount: p, mounted: m, beforeUpdate: h, updated: _, activated: v, deactivated: b, beforeDestroy: x, beforeUnmount: S, destroyed: C, unmounted: ee, render: w, renderTracked: T, renderTriggered: E, errorCaptured: te, serverPrefetch: D, expose: ne, inheritAttrs: O, components: re, directives: ie, filters: k } = t;
	if (u && yr(u, r, null), s) for (let e in s) {
		let t = s[e];
		g(t) && (r[e] = t.bind(n));
	}
	if (a) {
		let t = a.call(n, n);
		y(t) && (e.data = /* @__PURE__ */ kt(t));
	}
	if (_r = !0, o) for (let e in o) {
		let t = o[e], a = Q({
			get: g(t) ? t.bind(n, n) : g(t.get) ? t.get.bind(n, n) : i,
			set: !g(t) && g(t.set) ? t.set.bind(n) : i
		});
		Object.defineProperty(r, e, {
			enumerable: !0,
			configurable: !0,
			get: () => a.value,
			set: (e) => a.value = e
		});
	}
	if (c) for (let e in c) xr(c[e], r, n, e);
	if (l) {
		let e = g(l) ? l.call(n) : l;
		Reflect.ownKeys(e).forEach((t) => {
			En(t, e[t]);
		});
	}
	d && br(d, e, "c");
	function A(e, t) {
		f(t) ? t.forEach((t) => e(t.bind(n))) : t && e(t.bind(n));
	}
	if (A(er, p), A(tr, m), A(nr, h), A(rr, _), A(Jn, v), A(Yn, b), A(lr, te), A(cr, T), A(sr, E), A(ir, S), A(ar, ee), A(or, D), f(ne)) {
		if (ne.length) {
			let t = e.exposed ||= {};
			ne.forEach((e) => {
				Object.defineProperty(t, e, {
					get: () => n[e],
					set: (t) => n[e] = t,
					enumerable: !0
				});
			});
		} else e.exposed ||= {};
	}
	w && e.render === i && (e.render = w), O != null && (e.inheritAttrs = O), re && (e.components = re), ie && (e.directives = ie), D && Vn(e);
}
function yr(e, t, n = i) {
	f(e) && (e = Dr(e));
	for (let n in e) {
		let r = e[n], i;
		i = y(r) ? "default" in r ? Dn(r.from || n, r.default, !0) : Dn(r.from || n) : Dn(r), /* @__PURE__ */ B(i) ? Object.defineProperty(t, n, {
			enumerable: !0,
			configurable: !0,
			get: () => i.value,
			set: (e) => i.value = e
		}) : t[n] = i;
	}
}
function br(e, t, n) {
	tn(f(e) ? e.map((e) => e.bind(t.proxy)) : e.bind(t.proxy), t, n);
}
function xr(e, t, n, r) {
	let i = r.includes(".") ? Nn(n, r) : () => n[r];
	if (_(e)) {
		let n = t[e];
		g(n) && An(i, n);
	} else if (g(e)) An(i, e.bind(n));
	else if (y(e)) {
		if (f(e)) e.forEach((e) => xr(e, t, n, r));
		else {
			let r = g(e.handler) ? e.handler.bind(n) : t[e.handler];
			g(r) && An(i, r, e);
		}
	}
}
function Sr(e) {
	let t = e.type, { mixins: n, extends: r } = t, { mixins: i, optionsCache: a, config: { optionMergeStrategies: o } } = e.appContext, s = a.get(t), c;
	return s ? c = s : !i.length && !n && !r ? c = t : (c = {}, i.length && i.forEach((e) => Cr(c, e, o, !0)), Cr(c, t, o)), y(t) && a.set(t, c), c;
}
function Cr(e, t, n, r = !1) {
	let { mixins: i, extends: a } = t;
	a && Cr(e, a, n, !0), i && i.forEach((t) => Cr(e, t, n, !0));
	for (let i in t) if (!(r && i === "expose")) {
		let r = wr[i] || n && n[i];
		e[i] = r ? r(e[i], t[i]) : t[i];
	}
	return e;
}
var wr = {
	data: Tr,
	props: kr,
	emits: kr,
	methods: Or,
	computed: Or,
	beforeCreate: U,
	created: U,
	beforeMount: U,
	mounted: U,
	beforeUpdate: U,
	updated: U,
	beforeDestroy: U,
	beforeUnmount: U,
	destroyed: U,
	unmounted: U,
	activated: U,
	deactivated: U,
	errorCaptured: U,
	serverPrefetch: U,
	components: Or,
	directives: Or,
	watch: Ar,
	provide: Tr,
	inject: Er
};
function Tr(e, t) {
	return t ? e ? function() {
		return c(g(e) ? e.call(this, this) : e, g(t) ? t.call(this, this) : t);
	} : t : e;
}
function Er(e, t) {
	return Or(Dr(e), Dr(t));
}
function Dr(e) {
	if (f(e)) {
		let t = {};
		for (let n = 0; n < e.length; n++) t[e[n]] = e[n];
		return t;
	}
	return e;
}
function U(e, t) {
	return e ? [...new Set([].concat(e, t))] : t;
}
function Or(e, t) {
	return e ? c(/* @__PURE__ */ Object.create(null), e, t) : t;
}
function kr(e, t) {
	return e ? f(e) && f(t) ? [.../* @__PURE__ */ new Set([...e, ...t])] : c(/* @__PURE__ */ Object.create(null), gr(e), gr(t ?? {})) : t;
}
function Ar(e, t) {
	if (!e) return t;
	if (!t) return e;
	let n = c(/* @__PURE__ */ Object.create(null), e);
	for (let r in t) n[r] = U(e[r], t[r]);
	return n;
}
function jr() {
	return {
		app: null,
		config: {
			isNativeTag: a,
			performance: !1,
			globalProperties: {},
			optionMergeStrategies: {},
			errorHandler: void 0,
			warnHandler: void 0,
			compilerOptions: {}
		},
		mixins: [],
		components: {},
		directives: {},
		provides: /* @__PURE__ */ Object.create(null),
		optionsCache: /* @__PURE__ */ new WeakMap(),
		propsCache: /* @__PURE__ */ new WeakMap(),
		emitsCache: /* @__PURE__ */ new WeakMap()
	};
}
var Mr = 0;
function Nr(e, t) {
	return function(n, r = null) {
		g(n) || (n = c({}, n)), r != null && !y(r) && (r = null);
		let i = jr(), a = /* @__PURE__ */ new WeakSet(), o = [], s = !1, l = i.app = {
			_uid: Mr++,
			_component: n,
			_props: r,
			_container: null,
			_context: i,
			_instance: null,
			version: fa,
			get config() {
				return i.config;
			},
			set config(e) {},
			use(e, ...t) {
				return a.has(e) || (e && g(e.install) ? (a.add(e), e.install(l, ...t)) : g(e) && (a.add(e), e(l, ...t))), l;
			},
			mixin(e) {
				return i.mixins.includes(e) || i.mixins.push(e), l;
			},
			component(e, t) {
				return t ? (i.components[e] = t, l) : i.components[e];
			},
			directive(e, t) {
				return t ? (i.directives[e] = t, l) : i.directives[e];
			},
			mount(a, o, c) {
				if (!s) {
					let u = l._ceVNode || Y(n, r);
					return u.appContext = i, c === !0 ? c = "svg" : c === !1 && (c = void 0), o && t ? t(u, a) : e(u, a, c), s = !0, l._container = a, a.__vue_app__ = l, la(u.component);
				}
			},
			onUnmount(e) {
				o.push(e);
			},
			unmount() {
				s && (tn(o, l._instance, 16), e(null, l._container), delete l._container.__vue_app__);
			},
			provide(e, t) {
				return i.provides[e] = t, l;
			},
			runWithContext(e) {
				let t = Pr;
				Pr = l;
				try {
					return e();
				} finally {
					Pr = t;
				}
			}
		};
		return l;
	};
}
var Pr = null, Fr = (e, t) => t === "modelValue" || t === "model-value" ? e.modelModifiers : e[`${t}Modifiers`] || e[`${D(t)}Modifiers`] || e[`${O(t)}Modifiers`];
function Ir(e, t, ...r) {
	if (e.isUnmounted) return;
	let i = e.vnode.props || n, a = r, o = t.startsWith("update:"), s = o && Fr(i, t.slice(7));
	s && (s.trim && (a = r.map((e) => _(e) ? e.trim() : e)), s.number && (a = r.map(oe)));
	let c, l = i[c = ie(t)] || i[c = ie(D(t))];
	!l && o && (l = i[c = ie(O(t))]), l && tn(l, e, 6, a);
	let u = i[c + "Once"];
	if (u) {
		if (!e.emitted) e.emitted = {};
		else if (e.emitted[c]) return;
		e.emitted[c] = !0, tn(u, e, 6, a);
	}
}
var Lr = /* @__PURE__ */ new WeakMap();
function Rr(e, t, n = !1) {
	let r = n ? Lr : t.emitsCache, i = r.get(e);
	if (i !== void 0) return i;
	let a = e.emits, o = {}, s = !1;
	if (!g(e)) {
		let r = (e) => {
			let n = Rr(e, t, !0);
			n && (s = !0, c(o, n));
		};
		!n && t.mixins.length && t.mixins.forEach(r), e.extends && r(e.extends), e.mixins && e.mixins.forEach(r);
	}
	return !a && !s ? (y(e) && r.set(e, null), null) : (f(a) ? a.forEach((e) => o[e] = null) : c(o, a), y(e) && r.set(e, o), o);
}
function zr(e, t) {
	return !e || !o(t) ? !1 : (t = t.slice(2), t = t === "Once" ? t : t.replace(/Once$/, ""), d(e, t[0].toLowerCase() + t.slice(1)) || d(e, O(t)) || d(e, t));
}
function Br(e) {
	let { type: t, vnode: n, proxy: r, withProxy: i, propsOptions: [a], slots: o, attrs: c, emit: l, render: u, renderCache: d, props: f, data: p, setupState: m, ctx: h, inheritAttrs: g } = e, _ = Sn(e), v, y;
	try {
		if (n.shapeFlag & 4) {
			let e = i || r, t = e;
			v = Hi(u.call(t, e, d, f, m, p, h)), y = c;
		} else {
			let e = t;
			v = Hi(e.length > 1 ? e(f, {
				attrs: c,
				slots: o,
				emit: l
			}) : e(f, null)), y = t.props ? c : Vr(c);
		}
	} catch (t) {
		Ei.length = 0, nn(t, e, 1), v = Y(wi);
	}
	let b = v;
	if (y && g !== !1) {
		let e = Object.keys(y), { shapeFlag: t } = b;
		e.length && t & 7 && (a && e.some(s) && (y = Hr(y, a)), b = zi(b, y, !1, !0));
	}
	return n.dirs && (b = zi(b, null, !1, !0), b.dirs = b.dirs ? b.dirs.concat(n.dirs) : n.dirs), n.transition && zn(Fn(b.type) && Rn(b) || b, n.transition), v = b, Sn(_), v;
}
var Vr = (e) => {
	let t;
	for (let n in e) (n === "class" || n === "style" || o(n)) && ((t ||= {})[n] = e[n]);
	return t;
}, Hr = (e, t) => {
	let n = {};
	for (let r in e) (!s(r) || !(r.slice(9) in t)) && (n[r] = e[r]);
	return n;
};
function Ur(e, t, n) {
	let { props: r, children: i, component: a } = e, { props: o, children: s, patchFlag: c } = t, l = a.emitsOptions;
	if (t.dirs || t.transition) return !0;
	if (n && c >= 0) {
		if (c & 1024) return !0;
		if (c & 16) return r ? Wr(r, o, l) : !!o;
		if (c & 8) {
			let e = t.dynamicProps;
			for (let t = 0; t < e.length; t++) {
				let n = e[t];
				if (Gr(o, r, n) && !zr(l, n)) return !0;
			}
		}
	} else return (i || s) && (!s || !s.$stable) ? !0 : r === o ? !1 : r ? !o || Wr(r, o, l) : !!o;
	return !1;
}
function Wr(e, t, n) {
	let r = Object.keys(t);
	if (r.length !== Object.keys(e).length) return !0;
	for (let i = 0; i < r.length; i++) {
		let a = r[i];
		if (Gr(t, e, a) && !zr(n, a)) return !0;
	}
	return !1;
}
function Gr(e, t, n) {
	let r = e[n], i = t[n];
	return n === "style" && y(r) && y(i) ? !ge(r, i) : r !== i;
}
function Kr({ vnode: e, parent: t, suspense: n }, r) {
	for (; t;) {
		let n = t.subTree;
		if (n.suspense && n.suspense.activeBranch === e && (n.suspense.vnode.el = n.el = r, e = n), n === e) (e = t.vnode).el = r, t = t.parent;
		else break;
	}
	n && n.activeBranch === e && (n.vnode.el = r);
}
var qr = {}, Jr = () => Object.create(qr), Yr = (e) => Object.getPrototypeOf(e) === qr;
function Xr(e, t, n, r = !1) {
	let i = {}, a = Jr();
	e.propsDefaults = /* @__PURE__ */ Object.create(null), Qr(e, t, i, a);
	for (let t in e.propsOptions[0]) t in i || (i[t] = void 0);
	e.props = n ? r ? i : /* @__PURE__ */ At(i) : e.type.props ? i : a, e.attrs = a;
}
function Zr(e, t, n, r) {
	let { props: i, attrs: a, vnode: { patchFlag: o } } = e, s = /* @__PURE__ */ z(i), [c] = e.propsOptions, l = !1;
	if ((r || o > 0) && !(o & 16)) {
		if (o & 8) {
			let n = e.vnode.dynamicProps;
			for (let r = 0; r < n.length; r++) {
				let o = n[r];
				if (zr(e.emitsOptions, o)) continue;
				let u = t[o];
				if (c) {
					if (d(a, o)) u !== a[o] && (a[o] = u, l = !0);
					else {
						let t = D(o);
						i[t] = $r(c, s, t, u, e, !1);
					}
				} else u !== a[o] && (a[o] = u, l = !0);
			}
		}
	} else {
		Qr(e, t, i, a) && (l = !0);
		let r;
		for (let a in s) (!t || !d(t, a) && ((r = O(a)) === a || !d(t, r))) && (c ? n && (n[a] !== void 0 || n[r] !== void 0) && (i[a] = $r(c, s, a, void 0, e, !0)) : delete i[a]);
		if (a !== s) for (let e in a) (!t || !d(t, e)) && (delete a[e], l = !0);
	}
	l && Ye(e.attrs, "set", "");
}
function Qr(e, t, r, i) {
	let [a, o] = e.propsOptions, s = !1, c;
	if (t) for (let n in t) {
		if (T(n)) continue;
		let l = t[n], u;
		a && d(a, u = D(n)) ? !o || !o.includes(u) ? r[u] = l : (c ||= {})[u] = l : zr(e.emitsOptions, n) || (!(n in i) || l !== i[n]) && (i[n] = l, s = !0);
	}
	if (o) {
		let t = /* @__PURE__ */ z(r), i = c || n;
		for (let n = 0; n < o.length; n++) {
			let s = o[n];
			r[s] = $r(a, t, s, i[s], e, !d(i, s));
		}
	}
	return s;
}
function $r(e, t, n, r, i, a) {
	let o = e[n];
	if (o != null) {
		let e = d(o, "default");
		if (e && r === void 0) {
			let e = o.default;
			if (o.type !== Function && !o.skipFactory && g(e)) {
				let { propsDefaults: a } = i;
				if (n in a) r = a[n];
				else {
					let o = $i(i);
					r = a[n] = e.call(null, t), o();
				}
			} else r = e;
			i.ce && i.ce._setProp(n, r);
		}
		o[0] && (a && !e ? r = !1 : o[1] && (r === "" || r === O(n)) && (r = !0));
	}
	return r;
}
var ei = /* @__PURE__ */ new WeakMap();
function ti(e, t, i = !1) {
	let a = i ? ei : t.propsCache, o = a.get(e);
	if (o) return o;
	let s = e.props, l = {}, u = [], p = !1;
	if (!g(e)) {
		let n = (e) => {
			p = !0;
			let [n, r] = ti(e, t, !0);
			c(l, n), r && u.push(...r);
		};
		!i && t.mixins.length && t.mixins.forEach(n), e.extends && n(e.extends), e.mixins && e.mixins.forEach(n);
	}
	if (!s && !p) return y(e) && a.set(e, r), r;
	if (f(s)) for (let e = 0; e < s.length; e++) {
		let t = D(s[e]);
		ni(t) && (l[t] = n);
	}
	else if (s) for (let e in s) {
		let t = D(e);
		if (ni(t)) {
			let n = s[e], r = l[t] = f(n) || g(n) ? { type: n } : c({}, n), i = r.type, a = !1, o = !0;
			if (f(i)) for (let e = 0; e < i.length; ++e) {
				let t = i[e], n = g(t) && t.name;
				if (n === "Boolean") {
					a = !0;
					break;
				}
				n === "String" && (o = !1);
			}
			else a = g(i) && i.name === "Boolean";
			r[0] = a, r[1] = o, (a || d(r, "default")) && u.push(t);
		}
	}
	let m = [l, u];
	return y(e) && a.set(e, m), m;
}
function ni(e) {
	return e[0] !== "$" && !T(e);
}
var ri = (e) => e === "_" || e === "_ctx" || e === "$stable", ii = (e) => f(e) ? e.map(Hi) : [Hi(e)], ai = (e, t, n) => {
	if (t._n) return t;
	let r = Cn((...e) => ii(t(...e)), n);
	return r._c = !1, r;
}, oi = (e, t, n) => {
	let r = e._ctx;
	for (let n in e) {
		if (ri(n)) continue;
		let i = e[n];
		if (g(i)) t[n] = ai(n, i, r);
		else if (i != null) {
			let e = ii(i);
			t[n] = () => e;
		}
	}
}, si = (e, t) => {
	let n = ii(t);
	e.slots.default = () => n;
}, ci = (e, t, n) => {
	for (let r in t) (n || !ri(r)) && (e[r] = t[r]);
}, li = (e, t, n) => {
	let r = e.slots = Jr();
	if (e.vnode.shapeFlag & 32) {
		let e = t._;
		e ? (ci(r, t, n), n && ae(r, "_", e, !0)) : oi(t, r);
	} else t && si(e, t);
}, ui = (e, t, r) => {
	let { vnode: i, slots: a } = e, o = !0, s = n;
	if (i.shapeFlag & 32) {
		let e = t._;
		e ? r && e === 1 ? o = !1 : ci(a, t, r) : (o = !t.$stable, oi(t, a)), s = t;
	} else t && (si(e, t), s = { default: 1 });
	if (o) for (let e in a) !ri(e) && s[e] == null && delete a[e];
}, W = Si;
function di(e) {
	return fi(e);
}
function fi(e, t) {
	let a = se();
	a.__VUE__ = !0;
	let { insert: o, remove: s, patchProp: c, createElement: l, createText: u, createComment: d, setText: f, setElementText: p, parentNode: m, nextSibling: h, setScopeId: g = i, insertStaticContent: _ } = e, v = (e, t, n, r = null, i = null, a = null, o = void 0, s = null, c = !!t.dynamicChildren) => {
		if (e === t) return;
		e && !Pi(e, t) && (r = he(e), de(e, i, a, !0), e = null), t.patchFlag === -2 && (c = !1, t.dynamicChildren = null);
		let { type: l, ref: u, shapeFlag: d } = t;
		switch (l) {
			case Ci:
				y(e, t, n, r);
				break;
			case wi:
				b(e, t, n, r);
				break;
			case Ti:
				e ?? x(t, n, r, o);
				break;
			case G:
				re(e, t, n, r, i, a, o, s, c);
				break;
			default: d & 1 ? ee(e, t, n, r, i, a, o, s, c) : d & 6 ? ie(e, t, n, r, i, a, o, s, c) : (d & 64 || d & 128) && l.process(e, t, n, r, i, a, o, s, c, ve);
		}
		u != null && i ? Wn(u, e && e.ref, a, t || e, !t) : u == null && e && e.ref != null && Wn(e.ref, null, a, e, !0);
	}, y = (e, t, n, r) => {
		if (e == null) o(t.el = u(t.children), n, r);
		else {
			let n = t.el = e.el;
			t.children !== e.children && f(n, t.children);
		}
	}, b = (e, t, n, r) => {
		e == null ? o(t.el = d(t.children || ""), n, r) : t.el = e.el;
	}, x = (e, t, n, r) => {
		[e.el, e.anchor] = _(e.children, t, n, r, e.el, e.anchor);
	}, S = ({ el: e, anchor: t }, n, r) => {
		let i;
		for (; e && e !== t;) i = h(e), o(e, n, r), e = i;
		o(t, n, r);
	}, C = ({ el: e, anchor: t }) => {
		let n;
		for (; e && e !== t;) n = h(e), s(e), e = n;
		s(t);
	}, ee = (e, t, n, r, i, a, o, s, c) => {
		if (t.type === "svg" ? o = "svg" : t.type === "math" && (o = "mathml"), e == null) w(t, n, r, i, a, o, s, c);
		else {
			let n = e.el && e.el._isVueCE ? e.el : null;
			try {
				n && n._beginPatch(), D(e, t, i, a, o, s, c);
			} finally {
				n && n._endPatch();
			}
		}
	}, w = (e, t, n, r, i, a, s, u) => {
		let d, f, { props: m, shapeFlag: h, transition: g, dirs: _ } = e;
		if (d = e.el = l(e.type, a, m && m.is, m), h & 8 ? p(d, e.children) : h & 16 && te(e.children, d, null, r, i, pi(e, a), s, u), _ && Tn(e, null, r, "created"), E(d, e, e.scopeId, s, r), m) {
			for (let e in m) e !== "value" && !T(e) && c(d, e, null, m[e], a, r);
			"value" in m && c(d, "value", null, m.value, a), (f = m.onVnodeBeforeMount) && Ki(f, r, e);
		}
		_ && Tn(e, null, r, "beforeMount");
		let v = hi(i, g);
		v && g.beforeEnter(d), o(d, t, n), ((f = m && m.onVnodeMounted) || v || _) && W(() => {
			try {
				f && Ki(f, r, e), v && g.enter(d), _ && Tn(e, null, r, "mounted");
			} finally {}
		}, i);
	}, E = (e, t, n, r, i) => {
		if (n && g(e, n), r) for (let t = 0; t < r.length; t++) g(e, r[t]);
		if (i) {
			let n = i.subTree;
			if (t === n || xi(n.type) && (n.ssContent === t || n.ssFallback === t)) {
				let t = i.vnode;
				E(e, t, t.scopeId, t.slotScopeIds, i.parent);
			}
		}
	}, te = (e, t, n, r, i, a, o, s, c = 0) => {
		for (let l = c; l < e.length; l++) {
			let c = e[l] = s ? Ui(e[l]) : Hi(e[l]);
			v(null, c, t, n, r, i, a, o, s);
		}
	}, D = (e, t, r, i, a, o, s) => {
		let l = t.el = e.el, { patchFlag: u, dynamicChildren: d, dirs: f } = t;
		u |= e.patchFlag & 16;
		let m = e.props || n, h = t.props || n, g;
		if (r && mi(r, !1), (g = h.onVnodeBeforeUpdate) && Ki(g, r, t, e), f && Tn(t, e, r, "beforeUpdate"), r && mi(r, !0), d && (!e.dynamicChildren || e.dynamicChildren.length !== d.length) && (u = 0, s = !1, d = null), (m.innerHTML && h.innerHTML == null || m.textContent && h.textContent == null) && p(l, ""), d ? ne(e.dynamicChildren, d, l, r, i, pi(t, a), o) : s || ce(e, t, l, null, r, i, pi(t, a), o, !1), u > 0) {
			if (u & 16) O(l, m, h, r, a);
			else if (u & 2 && m.class !== h.class && c(l, "class", null, h.class, a), u & 4 && c(l, "style", m.style, h.style, a), u & 8) {
				let e = t.dynamicProps;
				for (let t = 0; t < e.length; t++) {
					let n = e[t], i = m[n], o = h[n];
					(o !== i || n === "value") && c(l, n, i, o, a, r);
				}
			}
			u & 1 && e.children !== t.children && p(l, t.children);
		} else !s && d == null && O(l, m, h, r, a);
		((g = h.onVnodeUpdated) || f) && W(() => {
			g && Ki(g, r, t, e), f && Tn(t, e, r, "updated");
		}, i);
	}, ne = (e, t, n, r, i, a, o) => {
		for (let s = 0; s < t.length; s++) {
			let c = e[s], l = t[s], u = c.el && (c.type === G || !Pi(c, l) || c.shapeFlag & 198) ? m(c.el) : n;
			v(c, l, u, null, r, i, a, o, !0);
		}
	}, O = (e, t, r, i, a) => {
		if (t !== r) {
			if (t !== n) for (let n in t) !T(n) && !(n in r) && c(e, n, t[n], null, a, i);
			for (let n in r) {
				if (T(n)) continue;
				let o = r[n], s = t[n];
				o !== s && n !== "value" && c(e, n, s, o, a, i);
			}
			"value" in r && c(e, "value", t.value, r.value, a);
		}
	}, re = (e, t, n, r, i, a, s, c, l) => {
		let d = t.el = e ? e.el : u(""), f = t.anchor = e ? e.anchor : u(""), { patchFlag: p, dynamicChildren: m, slotScopeIds: h } = t;
		h && (c = c ? c.concat(h) : h), e == null ? (o(d, n, r), o(f, n, r), te(t.children || [], n, f, i, a, s, c, l)) : p > 0 && p & 64 && m && e.dynamicChildren && e.dynamicChildren.length === m.length ? (ne(e.dynamicChildren, m, n, i, a, s, c), (t.key != null || i && t === i.subTree) && gi(e, t, !0)) : ce(e, t, n, f, i, a, s, c, l);
	}, ie = (e, t, n, r, i, a, o, s, c) => {
		t.slotScopeIds = s, e == null ? t.shapeFlag & 512 ? i.ctx.activate(t, n, r, o, c) : k(t, n, r, i, a, o, c) : ae(e, t, c);
	}, k = (e, t, n, r, i, a, o) => {
		let s = e.component = Yi(e, r, i);
		if (qn(e) && (s.ctx.renderer = ve), ra(s, !1, o), s.asyncDep) {
			if (i && i.registerDep(s, oe, o), !e.el) {
				let r = s.subTree = Y(wi);
				b(null, r, t, n), e.placeholder = r.el;
			}
		} else oe(s, e, t, n, i, a, o);
	}, ae = (e, t, n) => {
		let r = t.component = e.component;
		if (Ur(e, t, n)) {
			if (r.asyncDep && !r.asyncResolved) {
				j(r, t, n);
				return;
			}
			r.next = t, r.update();
		} else t.el = e.el, r.vnode = t;
	}, oe = (e, t, n, r, i, a, o) => {
		let s = () => {
			if (e.isMounted) {
				let { next: t, bu: n, u: r, parent: s, vnode: c } = e;
				{
					let n = vi(e);
					if (n) {
						t && (t.el = c.el, j(e, t, o)), n.asyncDep.then(() => {
							W(() => {
								e.isUnmounted || l();
							}, i);
						});
						return;
					}
				}
				let u = t, d;
				mi(e, !1), t ? (t.el = c.el, j(e, t, o)) : t = c, n && A(n), (d = t.props && t.props.onVnodeBeforeUpdate) && Ki(d, s, t, c), mi(e, !0);
				let f = Br(e), p = e.subTree;
				e.subTree = f, v(p, f, m(p.el), he(p), e, i, a), t.el = f.el, u === null && Kr(e, f.el), r && W(r, i), (d = t.props && t.props.onVnodeUpdated) && W(() => Ki(d, s, t, c), i);
			} else {
				let o, { el: s, props: c } = t, { bm: l, m: u, parent: d, root: f, type: p } = e, m = Kn(t);
				if (mi(e, !1), l && A(l), !m && (o = c && c.onVnodeBeforeMount) && Ki(o, d, t), mi(e, !0), s && ye) {
					let t = () => {
						e.subTree = Br(e), ye(s, e.subTree, e, i, null);
					};
					m && p.__asyncHydrate ? p.__asyncHydrate(s, e, t) : t();
				} else {
					f.ce && f.ce._hasShadowRoot() && f.ce._injectChildStyle(p, e.parent ? e.parent.type : void 0);
					let o = e.subTree = Br(e);
					v(null, o, n, r, e, i, a), t.el = o.el;
				}
				if (u && W(u, i), !m && (o = c && c.onVnodeMounted)) {
					let e = t;
					W(() => Ki(o, d, e), i);
				}
				(t.shapeFlag & 256 || d && Kn(d.vnode) && d.vnode.shapeFlag & 256) && e.a && W(e.a, i), e.isMounted = !0, t = n = r = null;
			}
		};
		e.scope.on();
		let c = e.effect = new we(s);
		e.scope.off();
		let l = e.update = c.run.bind(c), u = e.job = c.runIfDirty.bind(c);
		u.i = e, u.id = e.uid, c.scheduler = () => pn(u), mi(e, !0), l();
	}, j = (e, t, n) => {
		t.component = e;
		let r = e.vnode.props;
		e.vnode = t, e.next = null, Zr(e, t.props, r, n), ui(e, t.children, n), Re(), gn(e), ze();
	}, ce = (e, t, n, r, i, a, o, s, c = !1) => {
		let l = e && e.children, u = e ? e.shapeFlag : 0, d = t.children, { patchFlag: f, shapeFlag: m } = t;
		if (f > 0) {
			if (f & 128) {
				ue(l, d, n, r, i, a, o, s, c);
				return;
			}
			if (f & 256) {
				le(l, d, n, r, i, a, o, s, c);
				return;
			}
		}
		m & 8 ? (u & 16 && me(l, i, a), d !== l && p(n, d)) : u & 16 ? m & 16 ? ue(l, d, n, r, i, a, o, s, c) : me(l, i, a, !0) : (u & 8 && p(n, ""), m & 16 && te(d, n, r, i, a, o, s, c));
	}, le = (e, t, n, i, a, o, s, c, l) => {
		e ||= r, t ||= r;
		let u = e.length, d = t.length, f = Math.min(u, d), p;
		for (p = 0; p < f; p++) {
			let r = t[p] = l ? Ui(t[p]) : Hi(t[p]);
			v(e[p], r, n, null, a, o, s, c, l);
		}
		u > d ? me(e, a, o, !0, !1, f) : te(t, n, i, a, o, s, c, l, f);
	}, ue = (e, t, n, i, a, o, s, c, l) => {
		let u = 0, d = t.length, f = e.length - 1, p = d - 1;
		for (; u <= f && u <= p;) {
			let r = e[u], i = t[u] = l ? Ui(t[u]) : Hi(t[u]);
			if (Pi(r, i)) v(r, i, n, null, a, o, s, c, l);
			else break;
			u++;
		}
		for (; u <= f && u <= p;) {
			let r = e[f], i = t[p] = l ? Ui(t[p]) : Hi(t[p]);
			if (Pi(r, i)) v(r, i, n, null, a, o, s, c, l);
			else break;
			f--, p--;
		}
		if (u > f) {
			if (u <= p) {
				let e = p + 1, r = e < d ? t[e].el : i;
				for (; u <= p;) v(null, t[u] = l ? Ui(t[u]) : Hi(t[u]), n, r, a, o, s, c, l), u++;
			}
		} else if (u > p) for (; u <= f;) de(e[u], a, o, !0), u++;
		else {
			let m = u, h = u, g = /* @__PURE__ */ new Map();
			for (u = h; u <= p; u++) {
				let e = t[u] = l ? Ui(t[u]) : Hi(t[u]);
				e.key != null && g.set(e.key, u);
			}
			let _, y = 0, b = p - h + 1, x = !1, S = 0, C = Array(b);
			for (u = 0; u < b; u++) C[u] = 0;
			for (u = m; u <= f; u++) {
				let r = e[u];
				if (y >= b) {
					de(r, a, o, !0);
					continue;
				}
				let i;
				if (r.key != null) i = g.get(r.key);
				else for (_ = h; _ <= p; _++) if (C[_ - h] === 0 && Pi(r, t[_])) {
					i = _;
					break;
				}
				i === void 0 ? de(r, a, o, !0) : (C[i - h] = u + 1, i >= S ? S = i : x = !0, v(r, t[i], n, null, a, o, s, c, l), y++);
			}
			let ee = x ? _i(C) : r;
			for (_ = ee.length - 1, u = b - 1; u >= 0; u--) {
				let e = h + u, r = t[e], f = t[e + 1], p = e + 1 < d ? f.el || bi(f) : i;
				C[u] === 0 ? v(null, r, n, p, a, o, s, c, l) : x && (_ < 0 || u !== ee[_] ? M(r, n, p, 2) : _--);
			}
		}
	}, M = (e, t, n, r, i = null) => {
		let { el: a, type: c, transition: l, children: u, shapeFlag: d } = e;
		if (d & 6) {
			M(e.component.subTree, t, n, r);
			return;
		}
		if (d & 128) {
			e.suspense.move(t, n, r);
			return;
		}
		if (d & 64) {
			c.move(e, t, n, ve);
			return;
		}
		if (c === G) {
			o(a, t, n);
			for (let e = 0; e < u.length; e++) M(u[e], t, n, r);
			o(e.anchor, t, n);
			return;
		}
		if (c === Ti) {
			S(e, t, n);
			return;
		}
		if (r !== 2 && d & 1 && l) {
			if (r === 0) l.persisted && !a[In] ? o(a, t, n) : (l.beforeEnter(a), o(a, t, n), W(() => l.enter(a), i));
			else {
				let { leave: r, delayLeave: i, afterLeave: c } = l, u = () => {
					e.ctx.isUnmounted ? s(a) : o(a, t, n);
				}, d = () => {
					let e = a._isLeaving || !!a[In];
					a._isLeaving && a[In](!0), l.persisted && !e ? u() : r(a, () => {
						u(), c && c();
					});
				};
				i ? i(a, u, d) : d();
			}
		} else o(a, t, n);
	}, de = (e, t, n, r = !1, i = !1) => {
		let { type: a, props: o, ref: s, children: c, dynamicChildren: l, shapeFlag: u, patchFlag: d, dirs: f, cacheIndex: p, memo: m } = e;
		if (d === -2 && (i = !1), s != null && (Re(), Wn(s, null, n, e, !0), ze()), p != null && (t.renderCache[p] = void 0), u & 256) {
			t.ctx.deactivate(e);
			return;
		}
		let h = u & 1 && f, g = !Kn(e), _;
		if (g && (_ = o && o.onVnodeBeforeUnmount) && Ki(_, t, e), u & 6) pe(e.component, n, r);
		else {
			if (u & 128) {
				e.suspense.unmount(n, r);
				return;
			}
			h && Tn(e, null, t, "beforeUnmount"), u & 64 ? e.type.remove(e, t, n, ve, r) : l && !l.hasOnce && (a !== G || d > 0 && d & 64) ? me(l, t, n, !1, !0) : (a === G && d & 384 || !i && u & 16) && me(c, t, n), r && N(e);
		}
		let v = m != null && p == null;
		(g && (_ = o && o.onVnodeUnmounted) || h || v) && W(() => {
			_ && Ki(_, t, e), h && Tn(e, null, t, "unmounted"), v && (e.el = null);
		}, n);
	}, N = (e) => {
		let { type: t, el: n, anchor: r, transition: i } = e;
		if (t === G) {
			fe(n, r);
			return;
		}
		if (t === Ti) {
			C(e);
			return;
		}
		let a = () => {
			s(n), i && !i.persisted && i.afterLeave && i.afterLeave();
		};
		if (e.shapeFlag & 1 && i && !i.persisted) {
			let { leave: t, delayLeave: r } = i, o = () => t(n, a);
			r ? r(e.el, a, o) : o();
		} else a();
	}, fe = (e, t) => {
		let n;
		for (; e !== t;) n = h(e), s(e), e = n;
		s(t);
	}, pe = (e, t, n) => {
		let { bum: r, scope: i, job: a, subTree: o, um: s, m: c, a: l } = e;
		yi(c), yi(l), r && A(r), i.stop(), a && (a.flags |= 8, de(o, e, t, n)), s && W(s, t), W(() => {
			e.isUnmounted = !0;
		}, t);
	}, me = (e, t, n, r = !1, i = !1, a = 0) => {
		for (let o = a; o < e.length; o++) de(e[o], t, n, r, i);
	}, he = (e) => {
		if (e.shapeFlag & 6) return he(e.component.subTree);
		if (e.shapeFlag & 128) return e.suspense.next();
		let t = h(e.anchor || e.el), n = t && t[Pn];
		return n ? h(n) : t;
	}, ge = !1, _e = (e, t, n) => {
		let r;
		e == null ? t._vnode && (de(t._vnode, null, null, !0), r = t._vnode.component) : v(t._vnode || null, e, t, null, null, null, n), t._vnode = e, ge ||= (ge = !0, gn(r), _n(), !1);
	}, ve = {
		p: v,
		um: de,
		m: M,
		r: N,
		mt: k,
		mc: te,
		pc: ce,
		pbc: ne,
		n: he,
		o: e
	}, P, ye;
	return t && ([P, ye] = t(ve)), {
		render: _e,
		hydrate: P,
		createApp: Nr(_e, P)
	};
}
function pi({ type: e, props: t }, n) {
	return n === "svg" && e === "foreignObject" || n === "mathml" && e === "annotation-xml" && t && t.encoding && t.encoding.includes("html") ? void 0 : n;
}
function mi({ effect: e, job: t }, n) {
	n ? (e.flags |= 32, t.flags |= 4) : (e.flags &= -33, t.flags &= -5);
}
function hi(e, t) {
	return (!e || e && !e.pendingBranch) && t && !t.persisted;
}
function gi(e, t, n = !1) {
	let r = e.children, i = t.children;
	if (f(r) && f(i)) for (let e = 0; e < r.length; e++) {
		let t = r[e], a = i[e];
		a.shapeFlag & 1 && !a.dynamicChildren && ((a.patchFlag <= 0 || a.patchFlag === 32) && (a = i[e] = Ui(i[e]), a.el = t.el), !n && a.patchFlag !== -2 && gi(t, a)), a.type === Ci && (a.patchFlag === -1 && (a = i[e] = Ui(a)), a.el = t.el), a.type === wi && !a.el && (a.el = t.el);
	}
}
function _i(e) {
	let t = e.slice(), n = [0], r, i, a, o, s, c = e.length;
	for (r = 0; r < c; r++) {
		let c = e[r];
		if (c !== 0) {
			if (i = n[n.length - 1], e[i] < c) {
				t[r] = i, n.push(r);
				continue;
			}
			for (a = 0, o = n.length - 1; a < o;) s = a + o >> 1, e[n[s]] < c ? a = s + 1 : o = s;
			c < e[n[a]] && (a > 0 && (t[r] = n[a - 1]), n[a] = r);
		}
	}
	for (a = n.length, o = n[a - 1]; a-- > 0;) n[a] = o, o = t[o];
	return n;
}
function vi(e) {
	let t = e.subTree.component;
	if (t) return t.asyncDep && !t.asyncResolved ? t : vi(t);
}
function yi(e) {
	if (e) for (let t = 0; t < e.length; t++) e[t].flags |= 8;
}
function bi(e) {
	if (e.placeholder) return e.placeholder;
	let t = e.component;
	return t ? bi(t.subTree) : null;
}
var xi = (e) => e.__isSuspense;
function Si(e, t) {
	t && t.pendingBranch ? f(e) ? t.effects.push(...e) : t.effects.push(e) : hn(e);
}
var G = /* @__PURE__ */ Symbol.for("v-fgt"), Ci = /* @__PURE__ */ Symbol.for("v-txt"), wi = /* @__PURE__ */ Symbol.for("v-cmt"), Ti = /* @__PURE__ */ Symbol.for("v-stc"), Ei = [], Di = null;
function K(e = !1) {
	Ei.push(Di = e ? null : []);
}
function Oi() {
	Ei.pop(), Di = Ei[Ei.length - 1] || null;
}
var ki = 1;
function Ai(e, t = !1) {
	ki += e, e < 0 && Di && t && (Di.hasOnce = !0);
}
function ji(e) {
	return e.dynamicChildren = ki > 0 ? Di || r : null, Oi(), ki > 0 && Di && Di.push(e), e;
}
function q(e, t, n, r, i, a) {
	return ji(J(e, t, n, r, i, a, !0));
}
function Mi(e, t, n, r, i) {
	return ji(Y(e, t, n, r, i, !0));
}
function Ni(e) {
	return e ? e.__v_isVNode === !0 : !1;
}
function Pi(e, t) {
	return e.type === t.type && e.key === t.key;
}
var Fi = ({ key: e }) => e ?? null, Ii = ({ ref: e, ref_key: t, ref_for: n }) => (typeof e == "number" && (e = "" + e), e == null ? null : _(e) || /* @__PURE__ */ B(e) || g(e) ? {
	i: bn,
	r: e,
	k: t,
	f: !!n
} : e);
function J(e, t = null, n = null, r = 0, i = null, a = e === G ? 0 : 1, o = !1, s = !1) {
	let c = {
		__v_isVNode: !0,
		__v_skip: !0,
		type: e,
		props: t,
		key: t && Fi(t),
		ref: t && Ii(t),
		scopeId: xn,
		slotScopeIds: null,
		children: n,
		component: null,
		suspense: null,
		ssContent: null,
		ssFallback: null,
		dirs: null,
		transition: null,
		el: null,
		anchor: null,
		target: null,
		targetStart: null,
		targetAnchor: null,
		staticCount: 0,
		shapeFlag: a,
		patchFlag: r,
		dynamicProps: i,
		dynamicChildren: null,
		appContext: null,
		ctx: bn
	};
	return s ? (Wi(c, n), a & 128 && e.normalize(c)) : n && (c.shapeFlag |= _(n) ? 8 : 16), ki > 0 && !o && Di && (c.patchFlag > 0 || a & 6) && c.patchFlag !== 32 && Di.push(c), c;
}
var Y = Li;
function Li(e, t = null, n = null, r = 0, i = null, a = !1) {
	if ((!e || e === ur) && (e = wi), Ni(e)) {
		let r = zi(e, t, !0);
		return n && Wi(r, n), ki > 0 && !a && Di && (r.shapeFlag & 6 ? Di[Di.indexOf(e)] = r : Di.push(r)), r.patchFlag = -2, r;
	}
	if (ua(e) && (e = e.__vccOpts), t) {
		t = Ri(t);
		let { class: e, style: n } = t;
		e && !_(e) && (t.class = N(e)), y(n) && (/* @__PURE__ */ It(n) && !f(n) && (n = c({}, n)), t.style = ce(n));
	}
	let o = _(e) ? 1 : xi(e) ? 128 : Fn(e) ? 64 : y(e) ? 4 : g(e) ? 2 : 0;
	return J(e, t, n, r, i, o, a, !0);
}
function Ri(e) {
	return e ? /* @__PURE__ */ It(e) || Yr(e) ? c({}, e) : e : null;
}
function zi(e, t, n = !1, r = !1) {
	let { props: i, ref: a, patchFlag: o, children: s, transition: c } = e, l = t ? Gi(i || {}, t) : i, u = {
		__v_isVNode: !0,
		__v_skip: !0,
		type: e.type,
		props: l,
		key: l && Fi(l),
		ref: t && t.ref ? n && a ? f(a) ? a.concat(Ii(t)) : [a, Ii(t)] : Ii(t) : a,
		scopeId: e.scopeId,
		slotScopeIds: e.slotScopeIds,
		children: s,
		target: e.target,
		targetStart: e.targetStart,
		targetAnchor: e.targetAnchor,
		staticCount: e.staticCount,
		shapeFlag: e.shapeFlag,
		patchFlag: t && e.type !== G ? o === -1 ? 16 : o | 16 : o,
		dynamicProps: e.dynamicProps,
		dynamicChildren: e.dynamicChildren,
		appContext: e.appContext,
		dirs: e.dirs,
		transition: c,
		component: e.component,
		suspense: e.suspense,
		ssContent: e.ssContent && zi(e.ssContent),
		ssFallback: e.ssFallback && zi(e.ssFallback),
		placeholder: e.placeholder,
		el: e.el,
		anchor: e.anchor,
		ctx: e.ctx,
		ce: e.ce
	};
	return c && r && zn(u, c.clone(u)), u;
}
function X(e = " ", t = 0) {
	return Y(Ci, null, e, t);
}
function Bi(e, t) {
	let n = Y(Ti, null, e);
	return n.staticCount = t, n;
}
function Vi(e = "", t = !1) {
	return t ? (K(), Mi(wi, null, e)) : Y(wi, null, e);
}
function Hi(e) {
	return e == null || typeof e == "boolean" ? Y(wi) : f(e) ? Y(G, null, e.slice()) : Ni(e) ? Ui(e) : Y(Ci, null, String(e));
}
function Ui(e) {
	return e.el === null && e.patchFlag !== -1 || e.memo ? e : zi(e);
}
function Wi(e, t) {
	let n = 0, { shapeFlag: r } = e;
	if (t == null) t = null;
	else if (f(t)) n = 16;
	else if (typeof t == "object") {
		if (r & 65) {
			let n = t.default;
			n && (n._c && (n._d = !1), Wi(e, n()), n._c && (n._d = !0));
			return;
		}
		{
			n = 32;
			let r = t._;
			!r && !Yr(t) ? t._ctx = bn : r === 3 && bn && (bn.slots._ === 1 ? t._ = 1 : (t._ = 2, e.patchFlag |= 1024));
		}
	} else if (g(t)) {
		if (r & 65) {
			Wi(e, { default: t });
			return;
		}
		t = {
			default: t,
			_ctx: bn
		}, n = 32;
	} else t = String(t), r & 64 ? (n = 16, t = [X(t)]) : n = 8;
	e.children = t, e.shapeFlag |= n;
}
function Gi(...e) {
	let t = {};
	for (let n = 0; n < e.length; n++) {
		let r = e[n];
		for (let e in r) if (e === "class") t.class !== r.class && (t.class = N([t.class, r.class]));
		else if (e === "style") t.style = ce([t.style, r.style]);
		else if (o(e)) {
			let n = t[e], i = r[e];
			i && n !== i && !(f(n) && n.includes(i)) ? t[e] = n ? [].concat(n, i) : i : i == null && n == null && !s(e) && (t[e] = i);
		} else e !== "" && (t[e] = r[e]);
	}
	return t;
}
function Ki(e, t, n, r = null) {
	tn(e, t, 7, [n, r]);
}
var qi = jr(), Ji = 0;
function Yi(e, t, r) {
	let i = e.type, a = (t ? t.appContext : e.appContext) || qi, o = {
		uid: Ji++,
		vnode: e,
		type: i,
		parent: t,
		appContext: a,
		root: null,
		next: null,
		subTree: null,
		effect: null,
		update: null,
		job: null,
		scope: new xe(!0),
		render: null,
		proxy: null,
		exposed: null,
		exposeProxy: null,
		withProxy: null,
		provides: t ? t.provides : Object.create(a.provides),
		ids: t ? t.ids : [
			"",
			0,
			0
		],
		accessCache: null,
		renderCache: [],
		components: null,
		directives: null,
		propsOptions: ti(i, a),
		emitsOptions: Rr(i, a),
		emit: null,
		emitted: null,
		propsDefaults: n,
		inheritAttrs: i.inheritAttrs,
		ctx: n,
		data: n,
		props: n,
		attrs: n,
		slots: n,
		refs: n,
		setupState: n,
		setupContext: null,
		suspense: r,
		suspenseId: r ? r.pendingId : 0,
		asyncDep: null,
		asyncResolved: !1,
		isMounted: !1,
		isUnmounted: !1,
		isDeactivated: !1,
		bc: null,
		c: null,
		bm: null,
		m: null,
		bu: null,
		u: null,
		um: null,
		bum: null,
		da: null,
		a: null,
		rtg: null,
		rtc: null,
		ec: null,
		sp: null
	};
	return o.ctx = { _: o }, o.root = t ? t.root : o, o.emit = Ir.bind(null, o), e.ce && e.ce(o), o;
}
var Z = null, Xi = () => Z || bn, Zi, Qi;
{
	let e = se(), t = (t, n) => {
		let r;
		return (r = e[t]) || (r = e[t] = []), r.push(n), (e) => {
			r.length > 1 ? r.forEach((t) => t(e)) : r[0](e);
		};
	};
	Zi = t("__VUE_INSTANCE_SETTERS__", (e) => Z = e), Qi = t("__VUE_SSR_SETTERS__", (e) => na = e);
}
var $i = (e) => {
	let t = Z;
	return Zi(e), e.scope.on(), () => {
		e.scope.off(), Zi(t);
	};
}, ea = () => {
	Z && Z.scope.off(), Zi(null);
};
function ta(e) {
	return e.vnode.shapeFlag & 4;
}
var na = !1;
function ra(e, t = !1, n = !1) {
	t && Qi(t);
	let { props: r, children: i } = e.vnode, a = ta(e);
	Xr(e, r, a, t), li(e, i, n || t);
	let o = a ? ia(e, t) : void 0;
	return t && Qi(!1), o;
}
function ia(e, t) {
	let n = e.type;
	e.accessCache = /* @__PURE__ */ Object.create(null), e.proxy = new Proxy(e.ctx, hr);
	let { setup: r } = n;
	if (r) {
		Re();
		let n = e.setupContext = r.length > 1 ? ca(e) : null, i = $i(e), a = en(r, e, 0, [e.props, n]), o = b(a);
		if (ze(), i(), (o || e.sp) && !Kn(e) && Vn(e), o) {
			if (a.then(ea, ea), t) return a.then((n) => {
				Qi(!0);
				try {
					aa(e, n, t);
				} finally {
					Qi(!1);
				}
			}).catch((t) => {
				nn(t, e, 0);
			});
			e.asyncDep = a;
		} else aa(e, a, t);
	} else oa(e, t);
}
function aa(e, t, n) {
	g(t) ? e.type.__ssrInlineRender ? e.ssrRender = t : e.render = t : y(t) && (e.setupState = Gt(t)), oa(e, n);
}
function oa(e, t, n) {
	let r = e.type;
	e.render ||= r.render || i;
	{
		let t = $i(e);
		Re();
		try {
			vr(e);
		} finally {
			ze(), t();
		}
	}
}
var sa = { get(e, t) {
	return R(e, "get", ""), e[t];
} };
function ca(e) {
	return {
		attrs: new Proxy(e.attrs, sa),
		slots: e.slots,
		emit: e.emit,
		expose: (t) => {
			e.exposed = t || {};
		}
	};
}
function la(e) {
	return e.exposed ? e.exposeProxy ||= new Proxy(Gt(Lt(e.exposed)), {
		get(t, n) {
			if (n in t) return t[n];
			if (n in pr) return pr[n](e);
		},
		has(e, t) {
			return t in e || t in pr;
		}
	}) : e.proxy;
}
function ua(e) {
	return g(e) && "__vccOpts" in e;
}
var Q = (e, t) => /* @__PURE__ */ qt(e, t, na);
function da(e, t, n) {
	try {
		Ai(-1);
		let r = arguments.length;
		return r === 2 ? y(t) && !f(t) ? Ni(t) ? Y(e, null, [t]) : Y(e, t) : Y(e, null, t) : (r > 3 ? n = Array.prototype.slice.call(arguments, 2) : r === 3 && Ni(n) && (n = [n]), Y(e, t, n));
	} finally {
		Ai(1);
	}
}
var fa = "3.5.41", pa = void 0, ma = typeof window < "u" && window.trustedTypes;
if (ma) try {
	pa = /* @__PURE__ */ ma.createPolicy("vue", { createHTML: (e) => e });
} catch {}
var ha = pa ? (e) => pa.createHTML(e) : (e) => e, ga = "http://www.w3.org/2000/svg", _a = "http://www.w3.org/1998/Math/MathML", va = typeof document < "u" ? document : null, ya = va && /* @__PURE__ */ va.createElement("template"), ba = {
	insert: (e, t, n) => {
		t.insertBefore(e, n || null);
	},
	remove: (e) => {
		let t = e.parentNode;
		t && t.removeChild(e);
	},
	createElement: (e, t, n, r) => {
		let i = t === "svg" ? va.createElementNS(ga, e) : t === "mathml" ? va.createElementNS(_a, e) : n ? va.createElement(e, { is: n }) : va.createElement(e);
		return e === "select" && r && r.multiple != null && i.setAttribute("multiple", r.multiple), i;
	},
	createText: (e) => va.createTextNode(e),
	createComment: (e) => va.createComment(e),
	setText: (e, t) => {
		e.nodeValue = t;
	},
	setElementText: (e, t) => {
		e.textContent = t;
	},
	parentNode: (e) => e.parentNode,
	nextSibling: (e) => e.nextSibling,
	querySelector: (e) => va.querySelector(e),
	setScopeId(e, t) {
		e.setAttribute(t, "");
	},
	insertStaticContent(e, t, n, r, i, a) {
		let o = n ? n.previousSibling : t.lastChild;
		if (i && (i === a || i.nextSibling)) for (; t.insertBefore(i.cloneNode(!0), n), !(i === a || !(i = i.nextSibling)););
		else {
			ya.innerHTML = ha(r === "svg" ? `<svg>${e}</svg>` : r === "mathml" ? `<math>${e}</math>` : e);
			let i = ya.content;
			if (r === "svg" || r === "mathml") {
				let e = i.firstChild;
				for (; e.firstChild;) i.appendChild(e.firstChild);
				i.removeChild(e);
			}
			t.insertBefore(i, n);
		}
		return [o ? o.nextSibling : t.firstChild, n ? n.previousSibling : t.lastChild];
	}
}, xa = /* @__PURE__ */ Symbol("_vtc");
function Sa(e, t, n) {
	let r = e[xa];
	r && (t = (t ? [t, ...r] : [...r]).join(" ")), t == null ? e.removeAttribute("class") : n ? e.setAttribute("class", t) : e.className = t;
}
var Ca = /* @__PURE__ */ Symbol("_vod"), wa = /* @__PURE__ */ Symbol("_vsh"), Ta = /* @__PURE__ */ Symbol(""), Ea = /(?:^|;)\s*display\s*:/;
function Da(e, t, n) {
	let r = e.style, i = _(n), a = !1;
	if (n && !i) {
		if (t) {
			if (_(t)) for (let e of t.split(";")) {
				let t = e.slice(0, e.indexOf(":")).trim();
				n[t] ?? ka(r, t, "");
			}
			else for (let e in t) n[e] ?? ka(r, e, "");
		}
		for (let i in n) {
			i === "display" && (a = !0);
			let o = n[i];
			o == null ? ka(r, i, "") : Na(e, i, !_(t) && t ? t[i] : void 0, o) || ka(r, i, o);
		}
	} else if (i) {
		if (t !== n) {
			let e = r[Ta];
			e && (n += ";" + e), r.cssText = n, a = Ea.test(n);
		}
	} else t && e.removeAttribute("style");
	Ca in e && (e[Ca] = a ? r.display : "", e[wa] && (r.display = "none"));
}
var Oa = /\s*!important$/;
function ka(e, t, n) {
	if (f(n)) n.forEach((n) => ka(e, t, n));
	else if (n ??= "", t.startsWith("--")) e.setProperty(t, n);
	else {
		let r = Ma(e, t);
		Oa.test(n) ? e.setProperty(O(r), n.replace(Oa, ""), "important") : e[r] = n;
	}
}
var Aa = [
	"Webkit",
	"Moz",
	"ms"
], ja = {};
function Ma(e, t) {
	let n = ja[t];
	if (n) return n;
	let r = D(t);
	if (r !== "filter" && r in e) return ja[t] = r;
	r = re(r);
	for (let n = 0; n < Aa.length; n++) {
		let i = Aa[n] + r;
		if (i in e) return ja[t] = i;
	}
	return t;
}
function Na(e, t, n, r) {
	return e.tagName === "TEXTAREA" && (t === "width" || t === "height") && _(r) && n === r;
}
var Pa = "http://www.w3.org/1999/xlink";
function Fa(e, t, n, r, i, a = pe(t)) {
	r && t.startsWith("xlink:") ? n == null ? e.removeAttributeNS(Pa, t.slice(6, t.length)) : e.setAttributeNS(Pa, t, n) : n == null || a && !me(n) ? e.removeAttribute(t) : e.setAttribute(t, a ? "" : v(n) ? String(n) : n);
}
function Ia(e, t, n, r, i) {
	if (t === "innerHTML" || t === "textContent") {
		n != null && (e[t] = t === "innerHTML" ? ha(n) : n);
		return;
	}
	let a = e.tagName;
	if (t === "value" && a !== "PROGRESS" && !a.includes("-")) {
		let r = a === "OPTION" ? e.getAttribute("value") || "" : e.value, i = n == null ? e.type === "checkbox" ? "on" : "" : String(n);
		(r !== i || !("_value" in e)) && (e.value = i), n ?? e.removeAttribute(t), e._value = n;
		return;
	}
	let o = !1;
	if (n === "" || n == null) {
		let r = typeof e[t];
		r === "boolean" ? n = me(n) : n == null && r === "string" ? (n = "", o = !0) : r === "number" && (n = 0, o = !0);
	}
	try {
		e[t] = n;
	} catch {}
	o && e.removeAttribute(i || t);
}
function La(e, t, n, r) {
	e.addEventListener(t, n, r);
}
function Ra(e, t, n, r) {
	e.removeEventListener(t, n, r);
}
var za = /* @__PURE__ */ Symbol("_vei");
function Ba(e, t, n, r, i = null) {
	let a = e[za] || (e[za] = {}), o = a[t];
	if (r && o) o.value = r;
	else {
		let [n, s] = Ua(t);
		r ? La(e, n, a[t] = qa(r, i), s) : o && (Ra(e, n, o, s), a[t] = void 0);
	}
}
var Va = /(Once|Passive|Capture)$/, Ha = /^on:?(?:Once|Passive|Capture)$/;
function Ua(e) {
	let t, n;
	for (; (n = e.match(Va)) && !Ha.test(e);) t ||= {}, e = e.slice(0, e.length - n[1].length), t[n[1].toLowerCase()] = !0;
	return [e[2] === ":" ? e.slice(3) : O(e.slice(2)), t];
}
var Wa = 0, Ga = /* @__PURE__ */ Promise.resolve(), Ka = () => Wa ||= (Ga.then(() => Wa = 0), Date.now());
function qa(e, t) {
	let n = (e) => {
		if (!e._vts) e._vts = Date.now();
		else if (e._vts <= n.attached) return;
		let r = n.value;
		if (f(r)) {
			let n = e.stopImmediatePropagation;
			e.stopImmediatePropagation = () => {
				n.call(e), e._stopped = !0;
			};
			let i = r.slice(), a = [e];
			for (let n = 0; n < i.length && !e._stopped; n++) {
				let e = i[n];
				e && tn(e, t, 5, a);
			}
		} else tn(r, t, 5, [e]);
	};
	return n.value = e, n.attached = Ka(), n;
}
var Ja = (e) => e.charCodeAt(0) === 111 && e.charCodeAt(1) === 110 && e.charCodeAt(2) > 96 && e.charCodeAt(2) < 123, Ya = (e, t, n, r, i, a) => {
	let c = i === "svg";
	t === "class" ? Sa(e, r, c) : t === "style" ? Da(e, n, r) : o(t) ? s(t) || Ba(e, t, n, r, a) : (t[0] === "." ? (t = t.slice(1), !0) : t[0] === "^" ? (t = t.slice(1), !1) : Xa(e, t, r, c)) ? (Ia(e, t, r), !e.tagName.includes("-") && (t === "value" || t === "checked" || t === "selected") && Fa(e, t, r, c, a, t !== "value")) : e._isVueCE && (Za(e, t) || e._def.__asyncLoader && (/[A-Z]/.test(t) || !_(r))) ? Ia(e, D(t), r, a, t) : (t === "true-value" ? e._trueValue = r : t === "false-value" && (e._falseValue = r), Fa(e, t, r, c));
};
function Xa(e, t, n, r) {
	if (r) return !!(t === "innerHTML" || t === "textContent" || t in e && Ja(t) && g(n));
	if (t === "spellcheck" || t === "draggable" || t === "translate" || t === "autocorrect" || t === "sandbox" && e.tagName === "IFRAME" || t === "form" || t === "list" && e.tagName === "INPUT" || t === "type" && e.tagName === "TEXTAREA") return !1;
	if (t === "width" || t === "height") {
		let t = e.tagName;
		if (t === "IMG" || t === "VIDEO" || t === "CANVAS" || t === "SOURCE") return !1;
	}
	return Ja(t) && _(n) ? !1 : t in e;
}
function Za(e, t) {
	let n = e._def.props;
	if (!n) return !1;
	let r = D(t);
	return Array.isArray(n) ? n.some((e) => D(e) === r) : Object.keys(n).some((e) => D(e) === r);
}
var Qa = (e) => {
	let t = e.props["onUpdate:modelValue"] || !1;
	return f(t) ? (e) => A(t, e) : t;
};
function $a(e) {
	e.target.composing = !0;
}
function eo(e) {
	let t = e.target;
	t.composing && (t.composing = !1, t.dispatchEvent(new Event("input")));
}
var to = /* @__PURE__ */ Symbol("_assign"), no = /* @__PURE__ */ Symbol("_initialValue");
function ro(e, t, n) {
	return t && (e = e.trim()), n && (e = oe(e)), e;
}
var io = {
	created(e, { modifiers: { lazy: t, trim: n, number: r } }, i) {
		e.parentNode && (e.type === "text" ? e[no] = e.defaultValue.replace(/[\r\n]/g, "") : e.type === "textarea" && (e[no] = e.defaultValue.replace(/\r\n?/g, "\n"))), e[to] = Qa(i);
		let a = r || i.props && i.props.type === "number";
		La(e, t ? "change" : "input", (t) => {
			t.target.composing || e[to](ro(e.value, n, a));
		}), (n || a) && La(e, "change", () => {
			e.value = ro(e.value, n, a);
		}), t || (La(e, "compositionstart", $a), La(e, "compositionend", eo), La(e, "change", eo));
	},
	mounted(e, { value: t, modifiers: { trim: n, number: r } }) {
		let i = t ?? "", a = e[no];
		delete e[no], a !== void 0 && (e.type === "text" || e.type === "textarea") && e.value !== a ? e[to](ro(e.value, n, r)) : e.value = i;
	},
	beforeUpdate(e, { value: t, oldValue: n, modifiers: { lazy: r, trim: i, number: a } }, o) {
		if (e[to] = Qa(o), e.composing) return;
		let s = (a || e.type === "number") && !/^0\d/.test(e.value) ? oe(e.value) : e.value, c = t ?? "";
		if (s === c) return;
		let l = e.getRootNode();
		(l instanceof Document || l instanceof ShadowRoot) && l.activeElement === e && e.type !== "range" && (r && t === n || i && e.value.trim() === c) || (e.value = c);
	}
}, ao = {
	deep: !0,
	created(e, t, n) {
		e[to] = Qa(n), La(e, "change", () => {
			let t = e._modelValue, n = so(e), r = e.checked, i = e[to];
			if (f(t)) {
				let e = _e(t, n), a = e !== -1;
				if (r && !a) i(t.concat(n));
				else if (!r && a) {
					let n = [...t];
					n.splice(e, 1), i(n);
				}
			} else if (m(t)) {
				let e = new Set(t);
				r ? e.add(n) : e.delete(n), i(e);
			} else i(co(e, r));
		});
	},
	mounted: oo,
	beforeUpdate(e, t, n) {
		e[to] = Qa(n), oo(e, t, n);
	}
};
function oo(e, { value: t, oldValue: n }, r) {
	e._modelValue = t;
	let i;
	if (f(t)) i = _e(t, r.props.value) > -1;
	else if (m(t)) i = t.has(r.props.value);
	else {
		if (t === n) return;
		i = ge(t, co(e, !0));
	}
	e.checked !== i && (e.checked = i);
}
function so(e) {
	return "_value" in e ? e._value : e.value;
}
function co(e, t) {
	let n = t ? "_trueValue" : "_falseValue";
	return n in e ? e[n] : t;
}
var lo = /* @__PURE__ */ c({ patchProp: Ya }, ba), uo;
function fo() {
	return uo ||= di(lo);
}
var po = ((...e) => {
	let t = fo().createApp(...e), { mount: n } = t;
	return t.mount = (e) => {
		let r = ho(e);
		if (!r) return;
		let i = t._component;
		!g(i) && !i.render && !i.template && (i.template = r.innerHTML), r.nodeType === 1 && (r.textContent = "");
		let a = n(r, !1, mo(r));
		return r instanceof Element && (r.removeAttribute("v-cloak"), r.setAttribute("data-v-app", "")), a;
	}, t;
});
function mo(e) {
	if (e instanceof SVGElement) return "svg";
	if (typeof MathMLElement == "function" && e instanceof MathMLElement) return "mathml";
}
function ho(e) {
	return _(e) ? document.querySelector(e) : e;
}
//#endregion
//#region src/core/types.ts
var go = class extends Error {
	constructor(e) {
		super(e), this.name = "DatasetValidationError";
	}
}, _o = class extends Error {
	constructor(e) {
		super(e), this.name = "PlotConfigurationError";
	}
}, $ = class extends Error {
	constructor(e) {
		super(e), this.name = "StateValidationError";
	}
}, vo = [
	"accept",
	"channel",
	"roi_id"
];
function yo(e, t, n) {
	if (e == null || String(e).length === 0) throw new go(`Row ${t} has an empty row ID in ${JSON.stringify(n)}`);
	return String(e);
}
function bo(e, t) {
	let n = t.map((t) => t[e]).filter((e) => e != null);
	return {
		name: e,
		type: n.length > 0 && n.every((e) => typeof e == "number") ? "number" : n.length > 0 && n.every((e) => typeof e == "boolean") ? "boolean" : "string"
	};
}
function xo(e, t, n) {
	if (e !== null && typeof e != "string" && typeof e != "boolean" && !(typeof e == "number" && Number.isFinite(e))) throw new go(`Row ${t} column ${JSON.stringify(n)} must be string, finite number, boolean, or null`);
}
var So = class {
	rows;
	rowIdColumn;
	schema;
	rowIndexById;
	constructor(e) {
		if (!e.rowIdColumn) throw new go("rowIdColumn must not be empty");
		let t = /* @__PURE__ */ new Set();
		for (let n of e.rows) Object.keys(n).forEach((e) => t.add(e));
		if (!t.has(e.rowIdColumn)) throw new go(`Dataset is missing row-ID column ${JSON.stringify(e.rowIdColumn)}`);
		let n = /* @__PURE__ */ new Map(), r = e.rows.map((r, i) => {
			for (let e of t) {
				if (!(e in r)) throw new go(`Row ${i} is missing column ${JSON.stringify(e)}; use null for missing values`);
				xo(r[e], i, e);
			}
			let a = { ...r }, o = yo(a[e.rowIdColumn], i, e.rowIdColumn);
			if (n.has(o)) throw new go(`Duplicate row ID ${JSON.stringify(o)}`);
			return a[e.rowIdColumn] = o, n.set(o, i), Object.freeze(a);
		}), i = e.schema ? [...e.schema] : [...t].map((e) => bo(e, r)), a = new Set(i.map(({ name: e }) => e));
		for (let e of t) if (!a.has(e)) throw new go(`Schema does not declare column ${JSON.stringify(e)}`);
		this.rows = Object.freeze(r), this.rowIdColumn = e.rowIdColumn, this.schema = Object.freeze(i), this.rowIndexById = n;
	}
	preFilterColumns(e) {
		let t = new Set(this.schema.map(({ name: e }) => e));
		return (e ?? vo).filter((e) => t.has(e));
	}
	numericColumns() {
		return this.schema.filter(({ type: e }) => e === "number").map(({ name: e }) => e);
	}
	categoricalColumns() {
		return this.schema.filter(({ name: e, type: t }) => e !== this.rowIdColumn && t !== "number").map(({ name: e }) => e);
	}
	uniqueValues(e) {
		let t = /* @__PURE__ */ new Map();
		for (let n of this.rows) {
			let r = n[e];
			r != null && t.set(Co(r), r);
		}
		return [...t.entries()].sort(([e], [t]) => e.localeCompare(t)).map(([, e]) => e);
	}
};
function Co(e) {
	return String(e);
}
function wo(e, t) {
	return e.rows.flatMap((e, n) => {
		for (let [n, r] of Object.entries(t)) {
			if (r === null) continue;
			let t = e[n];
			if (t === void 0 || Co(t) !== Co(r)) return [];
		}
		return [n];
	});
}
function To(e) {
	if (e == null || typeof e == "boolean" || e === "") return null;
	let t = typeof e == "number" ? e : Number(e);
	return Number.isFinite(t) ? t : null;
}
//#endregion
//#region src/core/selection.ts
var Eo = Object.freeze({
	primaryRowId: null,
	selectedRowIds: Object.freeze([])
}), Do = class {
	#e = Eo;
	get value() {
		return this.#e;
	}
	reset() {
		this.#e = Eo;
	}
	set(e, t) {
		let n = [...new Set(e.selectedRowIds)];
		for (let e of n) if (!t.has(e)) throw RangeError(`Unknown row ID ${JSON.stringify(e)}`);
		if (e.primaryRowId !== null && !t.has(e.primaryRowId)) throw RangeError(`Unknown primary row ID ${JSON.stringify(e.primaryRowId)}`);
		e.primaryRowId !== null && !n.includes(e.primaryRowId) && n.unshift(e.primaryRowId), this.#e = Object.freeze({
			primaryRowId: e.primaryRowId,
			selectedRowIds: Object.freeze(n)
		});
	}
}, Oo = {
	"1x1": 1,
	"1x2": 2,
	"2x1": 2,
	"2x2": 4
}, ko = /* @__PURE__ */ new Set([
	"plotType",
	"preFilters",
	"xColumn",
	"yColumn",
	"groupColumn",
	"colorColumn",
	"useAbsoluteValue",
	"removeValuesThreshold",
	"swarmJitterAmount",
	"swarmGroupOffset",
	"jitterSeed",
	"histogramBins",
	"showRaw",
	"showMean",
	"showErrorBars",
	"errorBarType",
	"pointSize",
	"showLegend",
	"legendPosition",
	"showPlotlyToolbar",
	"showHover",
	"showAxes",
	"showHorizontalGrid",
	"showVerticalGrid",
	"cvEpsilon"
]);
function Ao(e) {
	let t = Oo[e];
	if (t === void 0) throw new $(`Unsupported layout ${JSON.stringify(e)}`);
	return t;
}
function jo(e) {
	let t = e.numericColumns();
	return {
		plotType: "scatter",
		preFilters: {},
		xColumn: t[0] ?? "",
		yColumn: t[1] ?? t[0] ?? "",
		groupColumn: e.preFilterColumns()[0] ?? null,
		colorColumn: null,
		useAbsoluteValue: !1,
		removeValuesThreshold: null,
		swarmJitterAmount: .35,
		swarmGroupOffset: .3,
		jitterSeed: 17,
		histogramBins: 50,
		showRaw: !0,
		showMean: !0,
		showErrorBars: !1,
		errorBarType: "sem",
		pointSize: 7,
		showLegend: !0,
		legendPosition: "bottom",
		showPlotlyToolbar: !0,
		showHover: !1,
		showAxes: !0,
		showHorizontalGrid: !0,
		showVerticalGrid: !0,
		cvEpsilon: .01
	};
}
function Mo(e) {
	return {
		schemaVersion: 1,
		layout: "1x1",
		activePlotIndex: 0,
		plots: Array.from({ length: 4 }, () => ({
			...jo(e),
			preFilters: {}
		}))
	};
}
function No(e, t, n) {
	if (!e.schema.some(({ name: e }) => e === t)) throw new $(`${n} references unknown column ${JSON.stringify(t)}`);
	if (t === e.rowIdColumn) throw new $(`${n} cannot use the row-ID column`);
}
function Po(e, t, n, r) {
	if (!Number.isFinite(e) || e < n || e > r) throw new $(`${t} must be between ${n} and ${r}`);
}
function Fo(e, t) {
	if (!t || typeof t != "object" || Array.isArray(t)) throw new $("PlotState must be an object");
	let n = Object.keys(t).filter((e) => !ko.has(e));
	if (n.length) throw new $(`Unknown PlotState field ${JSON.stringify(n[0])}`);
	let r = structuredClone(t);
	for (let e of [
		"useAbsoluteValue",
		"showRaw",
		"showMean",
		"showErrorBars",
		"showLegend",
		"showPlotlyToolbar",
		"showHover",
		"showAxes",
		"showHorizontalGrid",
		"showVerticalGrid"
	]) if (typeof r[e] != "boolean") throw new $(`${e} must be boolean`);
	if (!t.preFilters || typeof t.preFilters != "object" || Array.isArray(t.preFilters)) throw new $("preFilters must be an object");
	if (![
		"scatter",
		"swarm",
		"box",
		"violin",
		"histogram",
		"cumulativeHistogram"
	].includes(r.plotType)) throw new $(`Unsupported plot type ${JSON.stringify(r.plotType)}`);
	if (No(e, r.xColumn, "xColumn"), No(e, r.yColumn, "yColumn"), !e.numericColumns().includes(r.yColumn)) throw new $("yColumn must be numeric");
	if (["histogram", "cumulativeHistogram"].includes(r.plotType) && !e.numericColumns().includes(r.xColumn)) throw new $("Histogram xColumn must be numeric");
	if (r.groupColumn !== null && No(e, r.groupColumn, "groupColumn"), [
		"swarm",
		"box",
		"violin"
	].includes(r.plotType) && r.groupColumn === null) throw new $(`${r.plotType} requires groupColumn`);
	r.colorColumn !== null && No(e, r.colorColumn, "colorColumn");
	let i = new Set(e.categoricalColumns());
	if (r.groupColumn !== null && !i.has(r.groupColumn)) throw new $("groupColumn must be categorical");
	if (r.colorColumn !== null && !i.has(r.colorColumn)) throw new $("colorColumn must be categorical");
	for (let [t, n] of Object.entries(r.preFilters)) {
		if (No(e, t, "preFilter"), n === null) throw new $("Active preFilter values cannot be null");
		if (![
			"string",
			"number",
			"boolean"
		].includes(typeof n) || typeof n == "number" && !Number.isFinite(n)) throw new $("Active preFilter values must be finite scalar values");
	}
	if (r.removeValuesThreshold !== null && Po(r.removeValuesThreshold, "removeValuesThreshold", 0, 2 ** 53 - 1), Po(r.swarmJitterAmount, "swarmJitterAmount", 0, 2), Po(r.swarmGroupOffset, "swarmGroupOffset", 0, 2), Po(r.jitterSeed, "jitterSeed", 0, 2147483647), Po(r.histogramBins, "histogramBins", 1, 200), Po(r.pointSize, "pointSize", 1, 30), Po(r.cvEpsilon, "cvEpsilon", 0, 2 ** 53 - 1), !Number.isInteger(r.pointSize)) throw new $("pointSize must be an integer");
	if (!Number.isInteger(r.histogramBins)) throw new $("histogramBins must be an integer");
	if (!["std", "sem"].includes(r.errorBarType)) throw new $("errorBarType must be std or sem");
	if (![
		"bottom",
		"right",
		"top",
		"left"
	].includes(r.legendPosition)) throw new $("legendPosition must be bottom, right, top, or left");
	return r;
}
function Io(e, t) {
	if (!t || typeof t != "object" || Array.isArray(t)) throw new $("NicePoolState must be an object");
	let n = Object.keys(t).filter((e) => ![
		"schemaVersion",
		"layout",
		"activePlotIndex",
		"plots"
	].includes(e));
	if (n.length) throw new $(`Unknown NicePoolState field ${JSON.stringify(n[0])}`);
	if (t.schemaVersion !== 1) throw new $("NicePoolState schemaVersion must be 1");
	if (!(t.layout in Oo)) throw new $(`Unsupported layout ${JSON.stringify(t.layout)}`);
	if (!Array.isArray(t.plots) || t.plots.length !== 4) throw new $("NicePoolState must contain exactly four plots");
	let r = Ao(t.layout);
	if (!Number.isInteger(t.activePlotIndex) || t.activePlotIndex < 0 || t.activePlotIndex >= r) throw new $("activePlotIndex must identify a visible plot");
	return {
		schemaVersion: 1,
		layout: t.layout,
		activePlotIndex: t.activePlotIndex,
		plots: t.plots.map((t) => Fo(e, t))
	};
}
function Lo(e, t) {
	if (!t || typeof t != "object" || Array.isArray(t)) throw new $("PlotPreset must be an object");
	let n = Object.keys(t).filter((e) => ![
		"schemaVersion",
		"name",
		"plotState"
	].includes(e));
	if (n.length) throw new $(`Unknown PlotPreset field ${JSON.stringify(n[0])}`);
	let r = t.name.trim();
	if (t.schemaVersion !== 1) throw new $("PlotPreset schemaVersion must be 1");
	if (!r) throw new $("PlotPreset name must not be empty");
	return {
		schemaVersion: 1,
		name: r,
		plotState: Fo(e, t.plotState)
	};
}
//#endregion
//#region src/plots/prepare.ts
function Ro(e, t) {
	let n = To(e);
	if (n === null) return null;
	let r = t.useAbsoluteValue ? Math.abs(n) : n, i = t.removeValuesThreshold;
	return i !== null && Math.abs(r) > i ? null : r;
}
function zo(e, t) {
	if (!t.groupColumn) throw new _o(`${t.plotType} plot requires a group column`);
	let n = new Set(e.schema.map(({ name: e }) => e));
	if (!n.has(t.groupColumn)) throw new _o(`Unknown group column ${JSON.stringify(t.groupColumn)}`);
	if (!n.has(t.yColumn)) throw new _o(`Unknown Y column ${JSON.stringify(t.yColumn)}`);
	return wo(e, t.preFilters).flatMap((n) => {
		let { row: r, rowId: i, groupValue: a, colorValue: o } = Vo(e, n, t.groupColumn, t.colorColumn), s = Ro(r[t.yColumn], t);
		return s === null || a === null || t.colorColumn !== null && o === null ? [] : [{
			sourceIndex: n,
			rowId: i,
			groupValue: a,
			colorValue: o,
			y: s
		}];
	});
}
function Bo(e, t) {
	let n = new Set(e.schema.map(({ name: e }) => e));
	if (!n.has(t.xColumn)) throw new _o(`Unknown X column ${JSON.stringify(t.xColumn)}`);
	if (!n.has(t.yColumn)) throw new _o(`Unknown Y column ${JSON.stringify(t.yColumn)}`);
}
function Vo(e, t, n, r) {
	let i = e.rows[t];
	return {
		row: i,
		rowId: String(i[e.rowIdColumn]),
		groupValue: n && i[n] != null ? Co(i[n]) : null,
		colorValue: r && i[r] != null ? Co(i[r]) : null
	};
}
function Ho(e, t) {
	Bo(e, t);
	let n = e.schema.find(({ name: e }) => e === t.xColumn)?.type === "number", r = [];
	for (let i of wo(e, t.preFilters)) {
		let { row: a, rowId: o, groupValue: s, colorValue: c } = Vo(e, i, null, t.colorColumn), l = Ro(a[t.yColumn], t);
		if (l === null || t.colorColumn !== null && c === null) continue;
		let u = a[t.xColumn], d = n ? Ro(u, t) : u == null ? null : Co(u);
		d !== null && typeof d != "boolean" && r.push({
			rowId: o,
			sourceIndex: i,
			x: d,
			y: l,
			groupValue: s,
			colorValue: c
		});
	}
	return Object.freeze({
		type: "scatter",
		state: t,
		points: Object.freeze(r)
	});
}
function Uo(e, t) {
	let n = 2166136261 ^ t;
	for (let t = 0; t < e.length; t += 1) n ^= e.charCodeAt(t), n = Math.imul(n, 16777619);
	return n >>> 0;
}
function Wo(e, t) {
	let n = Uo(e, t);
	n += 1831565813;
	let r = n;
	return r = Math.imul(r ^ r >>> 15, r | 1), r ^= r + Math.imul(r ^ r >>> 7, r | 61), ((r ^ r >>> 14) >>> 0) / 4294967296;
}
function Go(e, t) {
	let n = zo(e, t), r = [...new Set(n.map(({ groupValue: e }) => e))].sort(), i = new Map(r.map((e, t) => [e, t])), a = [...new Set(n.map(({ colorValue: e }) => e).filter((e) => e !== null))].sort(), o = new Map(a.map((e, t) => [e, t])), s = n.map(({ sourceIndex: e, rowId: n, groupValue: r, colorValue: s, y: c }) => {
		let l = i.get(r), u = (Wo(`${n}\u0000${r}\u0000${s ?? ""}`, t.jitterSeed) - .5) * t.swarmJitterAmount, d = s === null ? 0 : o.get(s) ?? 0, f = l + (a.length > 1 ? (d - (a.length - 1) / 2) * t.swarmGroupOffset : 0);
		return {
			rowId: n,
			sourceIndex: e,
			category: r,
			x: f + u,
			centerX: f,
			y: c,
			groupValue: r,
			colorValue: s
		};
	});
	return Object.freeze({
		type: "swarm",
		state: t,
		categories: Object.freeze(r),
		points: Object.freeze(s)
	});
}
function Ko(e, t) {
	if (t.plotType !== "box" && t.plotType !== "violin") throw new _o("Distribution preparation requires box or violin state");
	let n = zo(e, t), r = [...new Set(n.map(({ groupValue: e }) => e))].sort(), i = n.map(({ sourceIndex: e, rowId: t, groupValue: n, colorValue: r, y: i }) => ({
		sourceIndex: e,
		rowId: t,
		x: n,
		y: i,
		groupValue: n,
		colorValue: r
	}));
	return Object.freeze({
		type: t.plotType,
		state: t,
		categories: Object.freeze(r),
		points: Object.freeze(i)
	});
}
function qo(e, t) {
	if (t.plotType !== "histogram" && t.plotType !== "cumulativeHistogram") throw new _o("Histogram preparation requires histogram state");
	if (!new Set(e.numericColumns()).has(t.xColumn)) throw new _o("Histogram X column must be numeric");
	let n = [];
	for (let r of wo(e, t.preFilters)) {
		let { row: i, rowId: a, groupValue: o, colorValue: s } = Vo(e, r, t.groupColumn, t.colorColumn), c = Ro(i[t.xColumn], t);
		c === null || t.groupColumn !== null && o === null || t.colorColumn !== null && s === null || n.push({
			sourceIndex: r,
			rowId: a,
			x: c,
			y: c,
			groupValue: o,
			colorValue: s
		});
	}
	if (!n.length) return Object.freeze({
		type: t.plotType,
		state: t,
		points: Object.freeze([]),
		bins: Object.freeze([])
	});
	let r = n.map(({ x: e }) => e), i = Math.min(...r), a = Math.max(...r);
	if (i === a) {
		let e = Math.abs(i) * .05 || .5;
		i -= e, a += e;
	}
	let o = (a - i) / t.histogramBins, s = /* @__PURE__ */ new Map();
	for (let e of n) {
		let t = JSON.stringify([e.groupValue, e.colorValue]), n = s.get(t) ?? [];
		n.push(e), s.set(t, n);
	}
	let c = [];
	for (let e of s.values()) {
		let n = Array.from({ length: t.histogramBins }, () => 0);
		for (let r of e) {
			let e = Math.min(t.histogramBins - 1, Math.floor((r.x - i) / o));
			n[Math.max(0, e)] += 1;
		}
		let r = 0;
		n.forEach((t, n) => {
			let a = i + n * o;
			r += t, c.push({
				groupValue: e[0].groupValue,
				colorValue: e[0].colorValue,
				lower: a,
				upper: a + o,
				center: a + o / 2,
				count: t,
				cumulativeCount: r,
				cumulativeProportion: r / e.length
			});
		});
	}
	return Object.freeze({
		type: t.plotType,
		state: t,
		points: Object.freeze(n),
		bins: Object.freeze(c)
	});
}
function Jo(e, t) {
	return t.plotType === "swarm" ? Go(e, t) : t.plotType === "box" || t.plotType === "violin" ? Ko(e, t) : t.plotType === "histogram" || t.plotType === "cumulativeHistogram" ? qo(e, t) : Ho(e, t);
}
//#endregion
//#region src/core/statistics.ts
function Yo(e, t) {
	if (!e.length) return null;
	let n = (e.length - 1) * t, r = Math.floor(n), i = n - r;
	return e[r] + ((e[r + 1] ?? e[r]) - e[r]) * i;
}
function Xo(e) {
	let t = e.filter(Number.isFinite).sort((e, t) => e - t), n = Yo(t, .25), r = Yo(t, .75);
	return {
		q1: n,
		q3: r,
		iqr: n === null || r === null ? null : r - n
	};
}
function Zo(e, t = 1e-10) {
	let n = e.filter(Number.isFinite).sort((e, t) => e - t), r = n.length;
	if (r === 0) return {
		count: r,
		min: null,
		max: null,
		mean: null,
		median: null,
		std: null,
		sem: null,
		cv: null
	};
	let i = n.reduce((e, t) => e + t, 0) / r, a = Math.floor(r / 2), o = r % 2 == 0 ? (n[a - 1] + n[a]) / 2 : n[a], s = null, c = null, l = null;
	if (r > 1) {
		let e = n.reduce((e, t) => e + (t - i) ** 2, 0) / (r - 1);
		s = Math.sqrt(e), c = s / Math.sqrt(r), Math.abs(i) >= t && (l = s / i);
	}
	return {
		count: r,
		min: n[0],
		max: n[r - 1],
		mean: i,
		median: o,
		std: s,
		sem: c,
		cv: l
	};
}
//#endregion
//#region src/plots/summary.ts
function Qo(e) {
	let t = /* @__PURE__ */ new Map();
	for (let n of e.points) {
		let e = JSON.stringify([n.groupValue, n.colorValue]), r = t.get(e) ?? {
			groupValue: n.groupValue,
			colorValue: n.colorValue,
			values: []
		};
		r.values.push(n.y), t.set(e, r);
	}
	let n = [...t.values()].sort((e, t) => `${e.groupValue ?? ""}\u0000${e.colorValue ?? ""}`.localeCompare(`${t.groupValue ?? ""}\u0000${t.colorValue ?? ""}`)).map(({ groupValue: t, colorValue: n, values: r }) => ({
		groupValue: t,
		colorValue: n,
		statistics: {
			...Zo(r, e.state.cvEpsilon),
			...e.type === "box" || e.type === "violin" ? Xo(r) : {}
		}
	}));
	return Object.freeze({
		plotType: e.type,
		parameters: e.state,
		aggregateRows: Object.freeze(n),
		representedRows: Object.freeze(e.type === "swarm" ? e.points.map((e) => ({
			rowId: e.rowId,
			x: e.category,
			y: e.y,
			groupValue: e.groupValue,
			colorValue: e.colorValue
		})) : e.points.map((e) => ({
			rowId: e.rowId,
			x: e.x,
			y: e.y,
			groupValue: e.groupValue,
			colorValue: e.colorValue
		}))),
		..."bins" in e ? { bins: Object.freeze(e.bins) } : {}
	});
}
//#endregion
//#region src/core/engine.ts
var $o = class {
	#e = null;
	#t = null;
	#n = new Do();
	get dataset() {
		if (!this.#e) throw Error("NicePool has no dataset; call setData first");
		return this.#e;
	}
	get plotState() {
		return this.state.plots[this.state.activePlotIndex];
	}
	get state() {
		if (!this.#t) throw Error("NicePool has no state; call setData first");
		return this.#t;
	}
	get selection() {
		return this.#n.value;
	}
	setData(e) {
		let t = new So(e);
		this.#e = t, this.#n.reset(), this.#t = Mo(t);
	}
	setState(e) {
		let t = Io(this.dataset, e);
		for (let e = 0; e < Ao(t.layout); e += 1) Jo(this.dataset, t.plots[e]);
		this.#t = t;
	}
	setPlotState(e, t = this.state.activePlotIndex) {
		if (!Number.isInteger(t) || t < 0 || t > 3) throw RangeError("plotIndex must be 0 through 3");
		let n = Fo(this.dataset, e);
		Jo(this.dataset, n);
		let r = [...this.state.plots];
		r[t] = n, this.#t = {
			...this.state,
			plots: r
		};
	}
	setLayout(e) {
		let t = Ao(e);
		this.#t = {
			...this.state,
			layout: e,
			activePlotIndex: Math.min(this.state.activePlotIndex, t - 1)
		};
	}
	setActivePlot(e) {
		if (!Number.isInteger(e) || e < 0 || e >= Ao(this.state.layout)) throw RangeError("Active plot must be visible in the current layout");
		this.#t = {
			...this.state,
			activePlotIndex: e
		};
	}
	setSelection(e) {
		this.#n.set(e, new Set(this.dataset.rowIndexById.keys()));
	}
	extendSelection(e, t = null) {
		this.setSelection({
			primaryRowId: t ?? this.selection.primaryRowId,
			selectedRowIds: [...this.selection.selectedRowIds, ...e]
		});
	}
	setPrimarySelection(e) {
		this.setSelection(e === null ? {
			primaryRowId: null,
			selectedRowIds: []
		} : {
			primaryRowId: e,
			selectedRowIds: [e]
		});
	}
	clearSelection() {
		this.#n.reset();
	}
	preparePlot(e = this.state.activePlotIndex) {
		let t = Jo(this.dataset, this.state.plots[e]);
		return {
			data: t,
			summary: Qo(t)
		};
	}
	prepareVisiblePlots() {
		return Array.from({ length: Ao(this.state.layout) }, (e, t) => this.preparePlot(t));
	}
	applyPlotPreset(e, t = this.state.activePlotIndex) {
		this.setPlotState(Lo(this.dataset, e).plotState, t);
	}
}, es = [
	"count",
	"min",
	"max",
	"mean",
	"median",
	"std",
	"sem",
	"cv"
];
function ts(e) {
	return e == null ? "" : (typeof e == "object" ? JSON.stringify(e) : String(e)).replaceAll("	", " ").replaceAll("\r", " ").replaceAll("\n", " ");
}
function ns(e) {
	return e.map(ts).join("	");
}
function rs(e, t = {}) {
	let n = t.includeParameters ?? !0, r = t.includeRepresentedRows ?? !0, i = [];
	if (n) {
		i.push("=== Plot state ===");
		for (let [t, n] of Object.entries(e.parameters)) i.push(ns([t, n]));
	}
	let a = e.plotType === "box" || e.plotType === "violin" ? [
		"count",
		"min",
		"q1",
		"median",
		"q3",
		"max",
		"iqr",
		"mean",
		"std",
		"sem",
		"cv"
	] : es;
	i.length && i.push(""), i.push("=== Summary table ===", ns([
		"group",
		"color",
		...a
	]));
	for (let t of e.aggregateRows) i.push(ns([
		t.groupValue ?? "Overall",
		t.colorValue,
		...a.map((e) => t.statistics[e])
	]));
	if (e.bins) {
		i.push("", "=== Bins ===", ns([
			"group",
			"color",
			"lower",
			"upper",
			"center",
			"count",
			"cumulative_count",
			"cumulative_proportion"
		]));
		for (let t of e.bins) i.push(ns([
			t.groupValue,
			t.colorValue,
			t.lower,
			t.upper,
			t.center,
			t.count,
			t.cumulativeCount,
			t.cumulativeProportion
		]));
	}
	if (r) {
		i.push("", "=== Raw data ===", ns([
			"row_id",
			"x",
			"y",
			"group",
			"color"
		]));
		for (let t of e.representedRows) i.push(ns([
			t.rowId,
			t.x,
			t.y,
			t.groupValue,
			t.colorValue
		]));
	}
	return i.join("\n");
}
//#endregion
//#region src/plots/plotly.ts
function is(e) {
	let t = /* @__PURE__ */ new Map();
	for (let n of e) {
		let e = n.colorValue ?? n.groupValue ?? "data", r = t.get(e) ?? [];
		r.push(n), t.set(e, r);
	}
	return [...t.entries()];
}
function as(e, t) {
	let n = new Set(t.selectedRowIds);
	return e.flatMap((e, t) => n.has(e.rowId) ? [t] : []);
}
function os(e, t, n, r) {
	return {
		type: "scattergl",
		mode: "markers",
		name: e,
		x: t.map(({ x: e }) => e),
		y: t.map(({ y: e }) => e),
		customdata: t.map(({ rowId: e }) => [e]),
		selectedpoints: as(t, n),
		marker: { size: r },
		selected: { marker: {
			size: r + 4,
			color: "#f97316"
		} },
		unselected: { marker: { opacity: n.selectedRowIds.length ? .28 : .9 } },
		hovertemplate: "row=%{customdata[0]}<br>x=%{x}<br>y=%{y}<extra>%{fullData.name}</extra>"
	};
}
function ss(e, t) {
	if (!e.state.showMean && !e.state.showErrorBars) return [];
	let n = /* @__PURE__ */ new Map();
	for (let t of e.points) {
		let e = JSON.stringify([t.category, t.colorValue]), r = n.get(e) ?? {
			centerX: t.centerX,
			values: []
		};
		r.values.push(t.y), n.set(e, r);
	}
	let r = [], i = [], a = [];
	for (let { centerX: t, values: o } of n.values()) {
		let n = o.reduce((e, t) => e + t, 0) / o.length, s = o.length > 1 ? o.reduce((e, t) => e + (t - n) ** 2, 0) / (o.length - 1) : 0, c = Math.sqrt(s);
		r.push(t), i.push(n), a.push(e.state.errorBarType === "sem" ? c / Math.sqrt(o.length) : c);
	}
	return [{
		type: "scatter",
		mode: e.state.showMean || e.state.showErrorBars ? "markers" : "none",
		name: `mean ± ${e.state.errorBarType}`,
		x: r,
		y: i,
		marker: e.state.showMean ? {
			symbol: "line-ew",
			size: 18,
			color: t === "dark" ? "#f8fafc" : "#111827",
			line: { width: 3 }
		} : {
			size: 1,
			color: "rgba(0,0,0,0)"
		},
		hoverinfo: "skip",
		showlegend: !1,
		...e.state.showErrorBars ? { error_y: {
			type: "data",
			array: a,
			visible: !0
		} } : {}
	}];
}
function cs(e) {
	return is(e.points).map(([t, n]) => ({
		type: e.type,
		name: t,
		x: n.map(({ x: e }) => e),
		y: n.map(({ y: e }) => e),
		customdata: n.map(({ rowId: e }) => [e]),
		showlegend: e.state.showLegend,
		...e.type === "box" ? {
			boxpoints: e.state.showRaw ? "all" : !1,
			jitter: .3,
			pointpos: 0
		} : {
			points: e.state.showRaw ? "all" : !1,
			pointpos: 0,
			jitter: .3,
			box: { visible: !0 },
			meanline: { visible: !0 }
		},
		hovertemplate: "row=%{customdata[0]}<br>group=%{x}<br>y=%{y}<extra>%{fullData.name}</extra>"
	}));
}
function ls(e) {
	let t = /* @__PURE__ */ new Map();
	for (let n of e.bins) {
		let e = JSON.stringify([n.groupValue, n.colorValue]), r = [n.groupValue, n.colorValue].filter((e) => e !== null).join(" / ") || "data", i = t.get(e) ?? {
			name: r,
			bins: []
		};
		t.set(e, {
			name: r,
			bins: [...i.bins, n]
		});
	}
	return [...t.values()].map(({ name: n, bins: r }) => e.type === "histogram" ? {
		type: "bar",
		name: n,
		x: r.map(({ center: e }) => e),
		y: r.map(({ count: e }) => e),
		width: r.map(({ lower: e, upper: t }) => t - e),
		opacity: t.size > 1 ? .65 : .9,
		hovertemplate: "bin=%{x}<br>count=%{y}<extra>%{fullData.name}</extra>"
	} : {
		type: "scatter",
		mode: "lines",
		name: n,
		x: [r[0].lower, ...r.map(({ upper: e }) => e)],
		y: [0, ...r.map(({ cumulativeProportion: e }) => e)],
		line: { shape: "hv" },
		hovertemplate: "x=%{x}<br>cumulative=%{y:.3f}<extra>%{fullData.name}</extra>"
	});
}
function us(e) {
	return e === "bottom" ? {
		orientation: "h",
		x: .5,
		xanchor: "center",
		y: -.2,
		yanchor: "top"
	} : e === "top" ? {
		orientation: "h",
		x: .5,
		xanchor: "center",
		y: 1.08,
		yanchor: "bottom"
	} : e === "left" ? {
		orientation: "v",
		x: -.03,
		xanchor: "right",
		y: 1,
		yanchor: "top"
	} : {
		orientation: "v",
		x: 1.02,
		xanchor: "left",
		y: 1,
		yanchor: "top"
	};
}
function ds(e, t, n = "dark") {
	let r;
	e.type === "box" || e.type === "violin" ? r = cs(e) : e.type === "histogram" || e.type === "cumulativeHistogram" ? r = ls(e) : (r = e.state.showRaw ? is(e.points).map(([n, r]) => os(n, r, t, e.state.pointSize)) : [], e.type === "swarm" && r.push(...ss(e, n)));
	let i = n === "dark", a = {
		color: i ? "#d1d5db" : "#374151",
		showline: e.state.showAxes,
		ticks: e.state.showAxes ? "outside" : "",
		showticklabels: e.state.showAxes,
		zeroline: e.state.showAxes,
		linecolor: i ? "#9ca3af" : "#6b7280",
		gridcolor: i ? "#374151" : "#e5e7eb",
		zerolinecolor: i ? "#6b7280" : "#9ca3af"
	}, o = {
		autosize: !0,
		margin: {
			l: e.state.legendPosition === "left" && e.state.showLegend ? 110 : 58,
			r: e.state.legendPosition === "right" && e.state.showLegend ? 110 : 20,
			t: e.state.legendPosition === "top" && e.state.showLegend ? 58 : 24,
			b: e.state.legendPosition === "bottom" && e.state.showLegend ? 90 : 64
		},
		paper_bgcolor: i ? "#111827" : "#ffffff",
		plot_bgcolor: i ? "#111827" : "#ffffff",
		font: { color: i ? "#e5e7eb" : "#172033" },
		dragmode: e.type === "scatter" || e.type === "swarm" ? "lasso" : "zoom",
		selectionrevision: JSON.stringify(t.selectedRowIds),
		showlegend: e.state.showLegend,
		hovermode: e.state.showHover ? "closest" : !1,
		legend: us(e.state.legendPosition),
		uirevision: "nicepool",
		xaxis: e.type === "swarm" ? {
			...a,
			title: { text: e.state.showAxes ? e.state.groupColumn ?? "" : "" },
			showgrid: e.state.showVerticalGrid,
			tickmode: "array",
			tickvals: e.categories.map((e, t) => t),
			ticktext: [...e.categories],
			tickangle: -25
		} : {
			...a,
			title: { text: e.state.showAxes ? e.type === "box" || e.type === "violin" ? e.state.groupColumn ?? "" : e.state.xColumn : "" },
			showgrid: e.state.showVerticalGrid
		},
		yaxis: {
			...a,
			title: { text: e.state.showAxes ? e.type === "histogram" ? "Count" : e.type === "cumulativeHistogram" ? "Cumulative proportion" : e.state.yColumn : "" },
			showgrid: e.state.showHorizontalGrid
		},
		...e.type === "histogram" ? { barmode: "overlay" } : {}
	};
	return {
		traces: r,
		layout: o,
		config: {
			responsive: !0,
			displaylogo: !1,
			displayModeBar: e.state.showPlotlyToolbar
		}
	};
}
function fs(e) {
	return Array.isArray(e) && e[0] != null ? String(e[0]) : e == null ? null : String(e);
}
function ps(e) {
	let t = (e?.points ?? []).flatMap(({ customdata: e }) => {
		let t = fs(e);
		return t === null ? [] : [t];
	});
	return [...new Set(t)];
}
//#endregion
//#region src/vue/PlotlyView.vue
var ms = /* @__PURE__ */ Bn({
	__name: "PlotlyView",
	props: {
		data: {},
		selection: {},
		theme: {}
	},
	emits: ["selection"],
	setup(t, { emit: n }) {
		let r = t, i = n, a = /* @__PURE__ */ V(null), o = null, s = null, c = 0, l = !1, u = null;
		function d() {
			let e = a.value?.getRootNode();
			if (!(e instanceof ShadowRoot) || e.querySelector("style[data-nicepool-plotly]")) return;
			let t = [...document.styleSheets].find((e) => e.ownerNode?.id === "plotly.js-style-global");
			if (!t) return;
			let n = document.createElement("style");
			n.dataset.nicepoolPlotly = "", n.textContent = [...t.cssRules].map((e) => e.cssText).join("\n"), e.prepend(n);
		}
		function f(e) {
			if (c > 0) return;
			let t = ps(e);
			i("selection", t, t[0] ?? null, l);
		}
		function p(e) {
			let t = ps(e)[0] ?? null;
			i("selection", t ? [t] : [], t, l);
		}
		function m(e) {
			e.key === "Shift" && (l = e.type === "keydown");
		}
		function h() {
			l = !1;
		}
		async function g() {
			if (!a.value) return;
			o ??= (await import("./plotly.min-BcXPG3hU.js").then((t) => /* @__PURE__ */ e(t.default, 1))).default, d();
			let t = ds(r.data, r.selection, r.theme);
			c += 1;
			try {
				await o.react(a.value, t.traces, t.layout, t.config);
			} finally {
				--c;
			}
			let n = a.value;
			u !== n && (u?.removeAllListeners("plotly_selected"), u?.removeAllListeners("plotly_click"), n?.on("plotly_selected", f), n?.on("plotly_click", p), u = n);
		}
		return tr(() => {
			window.addEventListener("keydown", m), window.addEventListener("keyup", m), window.addEventListener("blur", h), s = new ResizeObserver(() => {
				o && a.value && o.Plots.resize(a.value);
			}), a.value && s.observe(a.value), g();
		}), An(() => [
			r.data,
			r.selection,
			r.theme
		], () => void g(), { deep: !0 }), ir(() => {
			window.removeEventListener("keydown", m), window.removeEventListener("keyup", m), window.removeEventListener("blur", h), s?.disconnect(), u?.removeAllListeners("plotly_selected"), u?.removeAllListeners("plotly_click"), a.value && o?.purge(a.value);
		}), (e, t) => (K(), q("div", {
			ref_key: "host",
			ref: a,
			class: "nicepool-plot"
		}, null, 512));
	}
}), hs = { class: "nicepool-control-row" }, gs = ["value"], _s = ["value"], vs = ["value"], ys = ["value"], bs = ["disabled", "value"], xs = ["disabled", "value"], Ss = ["disabled", "value"], Cs = ["value"], ws = { key: 0 }, Ts = ["value", "onChange"], Es = ["value"], Ds = ["checked"], Os = { class: "nicepool-inline-option" }, ks = ["checked"], As = ["disabled", "value"], js = ["disabled", "value"], Ms = ["disabled", "value"], Ns = { class: "nicepool-control-group" }, Ps = ["disabled", "checked"], Fs = ["disabled", "checked"], Is = { class: "nicepool-inline-option" }, Ls = ["disabled", "checked"], Rs = ["disabled", "value"], zs = { class: "nicepool-display-options" }, Bs = { class: "nicepool-display-options-panel" }, Vs = { class: "nicepool-inline-option" }, Hs = ["checked"], Us = ["disabled", "value"], Ws = ["checked"], Gs = ["checked"], Ks = ["checked"], qs = ["checked"], Js = ["checked"], Ys = ["value"], Xs = ["value"], Zs = { class: "nicepool-control-row" }, Qs = ["disabled"], $s = { class: "nicepool-status" }, ec = { class: "nicepool-plot-region" }, tc = ["onClick"], nc = { class: "nicepool-plot-number" }, rc = {
	key: 0,
	class: "nicepool-error"
}, ic = {
	key: 1,
	class: "nicepool-main"
}, ac = {
	key: 2,
	class: "nicepool-summary-panel"
}, oc = { class: "nicepool-summary-content" }, sc = { class: "nicepool-summary-actions" }, cc = { role: "status" }, lc = { class: "nicepool-summary-table-scroll" }, uc = { key: 0 }, dc = { key: 1 }, fc = { key: 2 }, pc = { key: 0 }, mc = { key: 1 }, hc = { key: 2 }, gc = /* @__PURE__ */ Bn({
	__name: "NicePoolWidget",
	props: {
		dataset: {},
		presetStorageKey: { default: "" },
		theme: { default: "dark" }
	},
	emits: [
		"selection-change",
		"state-change",
		"presets-change",
		"theme-change",
		"data-reset"
	],
	setup(e, { expose: t, emit: n }) {
		let r = e, i = n, a = new $o(), o = /* @__PURE__ */ Bt([]), s = /* @__PURE__ */ V({
			primaryRowId: null,
			selectedRowIds: []
		}), c = /* @__PURE__ */ V([]), l = /* @__PURE__ */ V(""), u = /* @__PURE__ */ V(""), d = /* @__PURE__ */ V(null), f = /* @__PURE__ */ V(0), p = /* @__PURE__ */ V(r.theme), m = /* @__PURE__ */ V(290), h = /* @__PURE__ */ V(620), g = /* @__PURE__ */ V(""), _ = /* @__PURE__ */ V(!0), v = /* @__PURE__ */ V(!0), y = null;
		function b(e) {
			return JSON.parse(JSON.stringify(e));
		}
		function x(e, t = !1) {
			p.value = e, t && i("theme-change", e);
		}
		function S() {
			return p.value;
		}
		function C(e, t) {
			t.preventDefault(), y?.();
			let n = e === "vertical" ? t.clientX : t.clientY, r = e === "vertical" ? m.value : h.value, i = (t) => {
				let i = e === "vertical" ? t.clientX : t.clientY, a = r + i - n;
				e === "vertical" ? m.value = Math.min(520, Math.max(0, a)) : h.value = Math.min(1400, Math.max(320, a));
			}, a = () => {
				window.removeEventListener("pointermove", i), window.removeEventListener("pointerup", a), window.removeEventListener("pointercancel", a), document.body.classList.remove("nicepool-resizing"), y = null;
			};
			y = a, document.body.classList.add("nicepool-resizing"), window.addEventListener("pointermove", i), window.addEventListener("pointerup", a), window.addEventListener("pointercancel", a);
		}
		function ee(e, t) {
			let n = t.shiftKey ? 50 : 10;
			e === "vertical" && ["ArrowLeft", "ArrowRight"].includes(t.key) && (t.preventDefault(), m.value = Math.min(520, Math.max(0, m.value + (t.key === "ArrowRight" ? n : -n)))), e === "horizontal" && ["ArrowUp", "ArrowDown"].includes(t.key) && (t.preventDefault(), h.value = Math.min(1400, Math.max(320, h.value + (t.key === "ArrowDown" ? n : -n))));
		}
		let w = Q(() => (f.value, o.value.length ? a.state : null)), T = Q(() => w.value?.plots[w.value.activePlotIndex] ?? null), E = Q(() => w.value ? o.value[w.value.activePlotIndex]?.summary ?? null : null), te = Q(() => w.value ? Array.from({ length: Ao(w.value.layout) }, (e, t) => t) : []), D = Q(() => (f.value, o.value.length ? a.dataset.numericColumns() : [])), ne = Q(() => (f.value, o.value.length ? a.dataset.schema.map(({ name: e }) => e).filter((e) => e !== a.dataset.rowIdColumn) : [])), O = Q(() => (f.value, o.value.length ? a.dataset.categoricalColumns() : [])), re = Q(() => (f.value, o.value.length ? a.dataset.preFilterColumns() : [])), ie = Q(() => T.value?.plotType === "histogram" || T.value?.plotType === "cumulativeHistogram"), k = Q(() => T.value?.plotType === "swarm" || T.value?.plotType === "box" || T.value?.plotType === "violin"), A = Q(() => T.value?.plotType === "scatter" || T.value?.plotType === "swarm"), ae = Q(() => E.value?.plotType === "box" || E.value?.plotType === "violin"), oe = Q(() => ie.value ? D.value : ne.value);
		function j() {
			try {
				o.value = a.prepareVisiblePlots(), s.value = a.selection, d.value = null, f.value += 1;
			} catch (e) {
				d.value = e instanceof Error ? e.message : String(e);
			}
		}
		function se() {
			if (!r.presetStorageKey) return [];
			try {
				let e = JSON.parse(localStorage.getItem(r.presetStorageKey) ?? "[]");
				return Array.isArray(e) ? e.flatMap((e) => {
					try {
						return [Lo(a.dataset, e)];
					} catch {
						return [];
					}
				}) : [];
			} catch {
				return [];
			}
		}
		function le() {
			r.presetStorageKey && localStorage.setItem(r.presetStorageKey, JSON.stringify(c.value)), i("presets-change", xe());
		}
		function ue(e) {
			a.setData(e), c.value = se(), l.value = "", j(), i("data-reset");
		}
		function M(e) {
			T.value && (a.setPlotState({
				...T.value,
				...e
			}), j(), i("state-change", be()));
		}
		function de(e) {
			let t = [
				"swarm",
				"box",
				"violin"
			].includes(e), n = ["histogram", "cumulativeHistogram"].includes(e), r = t && T.value?.groupColumn === null ? O.value[0] ?? null : n ? null : T.value?.groupColumn, i = n && T.value && !D.value.includes(T.value.xColumn) ? D.value[0] ?? T.value.xColumn : T.value?.xColumn;
			M({
				plotType: e,
				...r === void 0 ? {} : { groupColumn: r },
				...i === void 0 ? {} : { xColumn: i }
			});
		}
		function fe(e, t) {
			if (!T.value) return;
			let n = { ...T.value.preFilters };
			t === "" ? delete n[e] : n[e] = t, M({ preFilters: n });
		}
		function pe(e) {
			a.setLayout(e), j(), i("state-change", be());
		}
		function me(e) {
			a.setActivePlot(e), j(), l.value = "", i("state-change", be());
		}
		function he(e, t, n = !1, r = !0) {
			n ? a.extendSelection(e, t) : a.setSelection({
				primaryRowId: t,
				selectedRowIds: e
			}), j(), r && i("selection-change", a.selection);
		}
		function ge() {
			if (!T.value) return;
			let e = u.value.trim();
			if (!e) {
				d.value = "Enter a preset name before saving.";
				return;
			}
			let t = Lo(a.dataset, {
				schemaVersion: 1,
				name: e,
				plotState: structuredClone(T.value)
			}), n = c.value.findIndex((t) => t.name === e);
			n >= 0 ? c.value.splice(n, 1, t) : c.value.push(t), c.value.sort((e, t) => e.name.localeCompare(t.name)), l.value = e, le(), d.value = null;
		}
		function _e(e) {
			if (l.value = e, !e) return;
			let t = c.value.find((t) => t.name === e);
			if (t) try {
				a.applyPlotPreset(b(t)), j(), i("state-change", be());
			} catch (e) {
				d.value = e instanceof Error ? e.message : String(e);
			}
		}
		function ve() {
			l.value && (c.value = c.value.filter(({ name: e }) => e !== l.value), l.value = "", le());
		}
		function ye(e) {
			a.setState(e), j();
		}
		function be() {
			return structuredClone(a.state);
		}
		function F(e) {
			c.value = e.map((e) => Lo(a.dataset, e)), le();
		}
		function xe() {
			return b(c.value);
		}
		function Se(e) {
			a.setSelection(e), j();
		}
		function I(e) {
			a.setPrimarySelection(e), j();
		}
		function Ce(e = !1) {
			a.clearSelection(), j(), e && i("selection-change", a.selection);
		}
		function we(e) {
			e.key !== "Escape" || !w.value || (e.preventDefault(), Ce(!0));
		}
		function Te() {
			return a.selection;
		}
		function Ee(e = a.state.activePlotIndex) {
			return o.value[e]?.summary ?? null;
		}
		async function De() {
			if (E.value) try {
				await navigator.clipboard.writeText(rs(E.value, {
					includeParameters: _.value,
					includeRepresentedRows: v.value
				})), g.value = "Copied";
			} catch (e) {
				g.value = "Copy failed", d.value = e instanceof Error ? e.message : String(e);
			}
		}
		function L(e) {
			return e === null ? "" : new Intl.NumberFormat(void 0, { maximumSignificantDigits: 6 }).format(e);
		}
		function Oe(e) {
			return e == null ? "" : typeof e == "object" ? JSON.stringify(e) : String(e);
		}
		return t({
			setData: ue,
			setState: ye,
			getState: be,
			setPlotPresets: F,
			getPlotPresets: xe,
			setSelection: Se,
			setPrimarySelection: I,
			clearSelection: Ce,
			getSelection: Te,
			getPlotSummary: Ee,
			setTheme: x,
			getTheme: S
		}), An(() => r.dataset, (e) => {
			e && ue(e);
		}, { immediate: !0 }), An(() => r.theme, (e) => x(e)), tr(() => window.addEventListener("keydown", we)), ir(() => {
			y?.(), window.removeEventListener("keydown", we);
		}), (e, t) => (K(), q("section", {
			class: N(["nicepool-shell", `nicepool-theme-${p.value}`]),
			style: ce({
				"--nicepool-controls-width": `${m.value}px`,
				"--nicepool-plot-height": `${h.value}px`
			})
		}, [
			w.value && T.value ? (K(), q("aside", {
				key: 0,
				class: N(["nicepool-controls", { "nicepool-controls-collapsed": m.value === 0 }])
			}, [
				J("div", hs, [J("label", null, [t[33] ||= X("Layout", -1), J("select", {
					value: w.value.layout,
					onChange: t[0] ||= (e) => pe(e.target.value)
				}, [...t[32] ||= [
					J("option", { value: "1x1" }, "1×1", -1),
					J("option", { value: "1x2" }, "1×2", -1),
					J("option", { value: "2x1" }, "2×1", -1),
					J("option", { value: "2x2" }, "2×2", -1)
				]], 40, gs)]), J("label", null, [t[34] ||= X("Edit plot", -1), J("select", {
					value: w.value.activePlotIndex,
					onChange: t[1] ||= (e) => me(Number(e.target.value))
				}, [(K(!0), q(G, null, dr(te.value, (e) => (K(), q("option", {
					key: e,
					value: e
				}, "Plot " + P(e + 1), 9, vs))), 128))], 40, _s)])]),
				J("label", null, [t[36] ||= X("Plot type", -1), J("select", {
					value: T.value.plotType,
					onChange: t[2] ||= (e) => de(e.target.value)
				}, [...t[35] ||= [Bi("<option value=\"scatter\">Scatter</option><option value=\"swarm\">Swarm</option><option value=\"box\">Box</option><option value=\"violin\">Violin</option><option value=\"histogram\">Histogram</option><option value=\"cumulativeHistogram\">Cumulative histogram</option>", 6)]], 40, ys)]),
				J("label", { class: N({ "nicepool-control-disabled": k.value }) }, [t[37] ||= X("X column", -1), J("select", {
					disabled: k.value,
					value: T.value.xColumn,
					onChange: t[3] ||= (e) => M({ xColumn: e.target.value })
				}, [(K(!0), q(G, null, dr(oe.value, (e) => (K(), q("option", { key: e }, P(e), 1))), 128))], 40, bs)], 2),
				J("label", { class: N({ "nicepool-control-disabled": ie.value }) }, [t[38] ||= X("Y column", -1), J("select", {
					disabled: ie.value,
					value: T.value.yColumn,
					onChange: t[4] ||= (e) => M({ yColumn: e.target.value })
				}, [(K(!0), q(G, null, dr(D.value, (e) => (K(), q("option", { key: e }, P(e), 1))), 128))], 40, xs)], 2),
				J("label", { class: N({ "nicepool-control-disabled": T.value.plotType === "scatter" }) }, [t[40] ||= X("Group", -1), J("select", {
					disabled: T.value.plotType === "scatter",
					value: T.value.groupColumn ?? "",
					onChange: t[5] ||= (e) => M({ groupColumn: e.target.value || null })
				}, [t[39] ||= J("option", { value: "" }, "Choose a group", -1), (K(!0), q(G, null, dr(O.value, (e) => (K(), q("option", { key: e }, P(e), 1))), 128))], 40, Ss)], 2),
				J("label", null, [t[42] ||= X("Color by", -1), J("select", {
					value: T.value.colorColumn ?? "",
					onChange: t[6] ||= (e) => M({ colorColumn: e.target.value || null })
				}, [t[41] ||= J("option", { value: "" }, "None", -1), (K(!0), q(G, null, dr(O.value, (e) => (K(), q("option", { key: e }, P(e), 1))), 128))], 40, Cs)]),
				re.value.length ? (K(), q("fieldset", ws, [t[44] ||= J("legend", null, "Filters", -1), (K(!0), q(G, null, dr(re.value, (e) => (K(), q("label", { key: e }, [X(P(e), 1), J("select", {
					value: String(T.value.preFilters[e] ?? ""),
					onChange: (t) => fe(e, t.target.value)
				}, [t[43] ||= J("option", { value: "" }, "All", -1), (K(!0), q(G, null, dr(Ut(a).dataset.uniqueValues(e), (e) => (K(), q("option", {
					key: String(e),
					value: String(e)
				}, P(e), 9, Es))), 128))], 40, Ts)]))), 128))])) : Vi("", !0),
				J("label", null, [t[45] ||= J("span", null, "Absolute values", -1), J("input", {
					type: "checkbox",
					checked: T.value.useAbsoluteValue,
					onChange: t[7] ||= (e) => M({ useAbsoluteValue: e.target.checked })
				}, null, 40, Ds)]),
				J("label", null, [t[46] ||= X("Keep within ±", -1), J("span", Os, [J("input", {
					type: "checkbox",
					"aria-label": "Exclude extreme values",
					checked: T.value.removeValuesThreshold !== null,
					onChange: t[8] ||= (e) => M({ removeValuesThreshold: e.target.checked ? 10 : null })
				}, null, 40, ks), J("input", {
					type: "number",
					min: "0",
					step: "0.5",
					"aria-label": "Extreme-value threshold",
					disabled: T.value.removeValuesThreshold === null,
					value: T.value.removeValuesThreshold ?? 10,
					onChange: t[9] ||= (e) => M({ removeValuesThreshold: Number(e.target.value) })
				}, null, 40, As)])]),
				J("label", { class: N({ "nicepool-control-disabled": !A.value }) }, [t[47] ||= X("Point size", -1), J("input", {
					type: "number",
					min: "1",
					max: "30",
					step: "1",
					disabled: !A.value,
					value: T.value.pointSize,
					onChange: t[10] ||= (e) => M({ pointSize: Number(e.target.value) })
				}, null, 40, js)], 2),
				J("label", { class: N({ "nicepool-control-disabled": !ie.value }) }, [t[48] ||= X("Histogram bins", -1), J("input", {
					type: "number",
					min: "1",
					max: "200",
					step: "1",
					disabled: !ie.value,
					value: T.value.histogramBins,
					onChange: t[11] ||= (e) => M({ histogramBins: Number(e.target.value) })
				}, null, 40, Ms)], 2),
				J("div", Ns, [
					J("label", { class: N({ "nicepool-control-disabled": !k.value }) }, [t[49] ||= J("span", null, "Raw points", -1), J("input", {
						type: "checkbox",
						disabled: !k.value,
						checked: T.value.showRaw,
						onChange: t[12] ||= (e) => M({ showRaw: e.target.checked })
					}, null, 40, Ps)], 2),
					J("label", { class: N({ "nicepool-control-disabled": T.value.plotType !== "swarm" }) }, [t[50] ||= J("span", null, "Show mean", -1), J("input", {
						type: "checkbox",
						disabled: T.value.plotType !== "swarm",
						checked: T.value.showMean,
						onChange: t[13] ||= (e) => M({ showMean: e.target.checked })
					}, null, 40, Fs)], 2),
					J("label", { class: N({ "nicepool-control-disabled": T.value.plotType !== "swarm" }) }, [t[52] ||= X("Error type", -1), J("span", Is, [J("input", {
						type: "checkbox",
						"aria-label": "Show error bars",
						disabled: T.value.plotType !== "swarm",
						checked: T.value.showErrorBars,
						onChange: t[14] ||= (e) => M({ showErrorBars: e.target.checked })
					}, null, 40, Ls), J("select", {
						"aria-label": "Error type",
						disabled: T.value.plotType !== "swarm" || !T.value.showErrorBars,
						value: T.value.errorBarType,
						onChange: t[15] ||= (e) => M({ errorBarType: e.target.value })
					}, [...t[51] ||= [J("option", { value: "sem" }, "Standard error (SE)", -1), J("option", { value: "std" }, "Standard deviation (SD)", -1)]], 40, Rs)])], 2)
				]),
				J("details", zs, [t[60] ||= J("summary", null, [J("span", { "aria-hidden": "true" }, "☰"), X(" Display options")], -1), J("div", Bs, [
					J("label", null, [t[54] ||= X("Legend position", -1), J("span", Vs, [J("input", {
						type: "checkbox",
						"aria-label": "Show legend",
						checked: T.value.showLegend,
						onChange: t[16] ||= (e) => M({ showLegend: e.target.checked })
					}, null, 40, Hs), J("select", {
						"aria-label": "Legend position",
						disabled: !T.value.showLegend,
						value: T.value.legendPosition,
						onChange: t[17] ||= (e) => M({ legendPosition: e.target.value })
					}, [...t[53] ||= [
						J("option", { value: "bottom" }, "Bottom", -1),
						J("option", { value: "right" }, "Right", -1),
						J("option", { value: "top" }, "Top", -1),
						J("option", { value: "left" }, "Left", -1)
					]], 40, Us)])]),
					J("label", null, [t[55] ||= J("span", null, "Plotly toolbar", -1), J("input", {
						type: "checkbox",
						checked: T.value.showPlotlyToolbar,
						onChange: t[18] ||= (e) => M({ showPlotlyToolbar: e.target.checked })
					}, null, 40, Ws)]),
					J("label", null, [t[56] ||= J("span", null, "Hover", -1), J("input", {
						type: "checkbox",
						checked: T.value.showHover,
						onChange: t[19] ||= (e) => M({ showHover: e.target.checked })
					}, null, 40, Gs)]),
					J("label", null, [t[57] ||= J("span", null, "Axes", -1), J("input", {
						type: "checkbox",
						checked: T.value.showAxes,
						onChange: t[20] ||= (e) => M({ showAxes: e.target.checked })
					}, null, 40, Ks)]),
					J("label", null, [t[58] ||= J("span", null, "Horizontal grid", -1), J("input", {
						type: "checkbox",
						checked: T.value.showHorizontalGrid,
						onChange: t[21] ||= (e) => M({ showHorizontalGrid: e.target.checked })
					}, null, 40, qs)]),
					J("label", null, [t[59] ||= J("span", null, "Vertical grid", -1), J("input", {
						type: "checkbox",
						checked: T.value.showVerticalGrid,
						onChange: t[22] ||= (e) => M({ showVerticalGrid: e.target.checked })
					}, null, 40, Js)])
				])]),
				J("fieldset", null, [
					t[64] ||= J("legend", null, "Saved plot", -1),
					J("label", null, [t[62] ||= X("Preset", -1), J("select", {
						value: l.value,
						onChange: t[23] ||= (e) => _e(e.target.value)
					}, [t[61] ||= J("option", { value: "" }, "None", -1), (K(!0), q(G, null, dr(c.value, (e) => (K(), q("option", {
						key: e.name,
						value: e.name
					}, P(e.name), 9, Xs))), 128))], 40, Ys)]),
					J("label", null, [t[63] ||= X("Name", -1), wn(J("input", {
						"onUpdate:modelValue": t[24] ||= (e) => u.value = e,
						type: "text",
						placeholder: "Preset name"
					}, null, 512), [[io, u.value]])]),
					J("div", Zs, [J("button", {
						type: "button",
						onClick: ge
					}, "Save"), J("button", {
						type: "button",
						disabled: !l.value,
						onClick: ve
					}, "Delete", 8, Qs)])
				]),
				J("button", {
					type: "button",
					onClick: t[25] ||= (e) => Ce(!0)
				}, "Clear selection"),
				J("p", $s, "Selected " + P(s.value.selectedRowIds.length), 1)
			], 2)) : Vi("", !0),
			J("div", {
				class: "nicepool-splitter nicepool-splitter-vertical",
				role: "separator",
				"aria-label": "Resize controls",
				"aria-orientation": "vertical",
				tabindex: "0",
				onPointerdown: t[26] ||= (e) => C("vertical", e),
				onKeydown: t[27] ||= (e) => ee("vertical", e)
			}, null, 32),
			J("section", ec, [
				w.value ? (K(), q("main", {
					key: 0,
					class: N(["nicepool-main nicepool-grid", `nicepool-layout-${w.value.layout}`])
				}, [(K(!0), q(G, null, dr(o.value, (e, t) => (K(), q("section", {
					key: t,
					class: N(["nicepool-plot-cell", { "nicepool-plot-active": t === w.value.activePlotIndex }]),
					onClick: (e) => me(t)
				}, [J("span", nc, "Plot " + P(t + 1), 1), Y(ms, {
					data: e.data,
					selection: s.value,
					theme: p.value,
					onSelection: he
				}, null, 8, [
					"data",
					"selection",
					"theme"
				])], 10, tc))), 128)), d.value ? (K(), q("p", rc, P(d.value), 1)) : Vi("", !0)], 2)) : (K(), q("main", ic, [...t[65] ||= [J("p", { class: "nicepool-empty" }, "Set a dataset to begin.", -1)]])),
				J("div", {
					class: "nicepool-splitter nicepool-splitter-horizontal",
					role: "separator",
					"aria-label": "Resize plots",
					"aria-orientation": "horizontal",
					tabindex: "0",
					onPointerdown: t[28] ||= (e) => C("horizontal", e),
					onKeydown: t[29] ||= (e) => ee("horizontal", e)
				}, null, 32),
				E.value ? (K(), q("details", ac, [J("summary", null, "Plot " + P(w.value.activePlotIndex + 1) + " summary · " + P(E.value.representedRows.length) + " rows", 1), J("div", oc, [J("div", sc, [
					J("button", {
						type: "button",
						onClick: De
					}, "Copy Summary"),
					J("label", null, [wn(J("input", {
						"onUpdate:modelValue": t[30] ||= (e) => _.value = e,
						type: "checkbox"
					}, null, 512), [[ao, _.value]]), t[66] ||= X(" Plot State", -1)]),
					J("label", null, [wn(J("input", {
						"onUpdate:modelValue": t[31] ||= (e) => v.value = e,
						type: "checkbox"
					}, null, 512), [[ao, v.value]]), t[67] ||= X(" Raw Data", -1)]),
					J("span", cc, P(g.value), 1)
				]), J("div", lc, [
					_.value ? (K(), q(G, { key: 0 }, [t[68] ||= J("h3", null, "Plot State", -1), J("table", null, [J("tbody", null, [(K(!0), q(G, null, dr(E.value.parameters, (e, t) => (K(), q("tr", { key: t }, [J("th", null, P(t), 1), J("td", null, P(Oe(e)), 1)]))), 128))])])], 64)) : Vi("", !0),
					t[83] ||= J("h3", null, "Summary", -1),
					J("table", null, [J("thead", null, [J("tr", null, [
						t[69] ||= J("th", null, "Group", -1),
						t[70] ||= J("th", null, "Color", -1),
						t[71] ||= J("th", null, "Count", -1),
						t[72] ||= J("th", null, "Min", -1),
						ae.value ? (K(), q("th", uc, "Q1")) : Vi("", !0),
						t[73] ||= J("th", null, "Median", -1),
						ae.value ? (K(), q("th", dc, "Q3")) : Vi("", !0),
						t[74] ||= J("th", null, "Max", -1),
						ae.value ? (K(), q("th", fc, "IQR")) : Vi("", !0),
						t[75] ||= J("th", null, "Mean", -1),
						t[76] ||= J("th", null, "SD", -1),
						t[77] ||= J("th", null, "SE", -1),
						t[78] ||= J("th", null, "CV", -1)
					])]), J("tbody", null, [(K(!0), q(G, null, dr(E.value.aggregateRows, (e, t) => (K(), q("tr", { key: t }, [
						J("td", null, P(e.groupValue ?? "Overall"), 1),
						J("td", null, P(e.colorValue ?? ""), 1),
						J("td", null, P(e.statistics.count), 1),
						J("td", null, P(L(e.statistics.min)), 1),
						ae.value ? (K(), q("td", pc, P(L(e.statistics.q1 ?? null)), 1)) : Vi("", !0),
						J("td", null, P(L(e.statistics.median)), 1),
						ae.value ? (K(), q("td", mc, P(L(e.statistics.q3 ?? null)), 1)) : Vi("", !0),
						J("td", null, P(L(e.statistics.max)), 1),
						ae.value ? (K(), q("td", hc, P(L(e.statistics.iqr ?? null)), 1)) : Vi("", !0),
						J("td", null, P(L(e.statistics.mean)), 1),
						J("td", null, P(L(e.statistics.std)), 1),
						J("td", null, P(L(e.statistics.sem)), 1),
						J("td", null, P(L(e.statistics.cv)), 1)
					]))), 128))])]),
					E.value.bins ? (K(), q(G, { key: 1 }, [t[80] ||= J("h3", null, "Bins", -1), J("table", null, [t[79] ||= J("thead", null, [J("tr", null, [
						J("th", null, "Group"),
						J("th", null, "Color"),
						J("th", null, "Lower"),
						J("th", null, "Upper"),
						J("th", null, "Center"),
						J("th", null, "Count"),
						J("th", null, "Cumulative count"),
						J("th", null, "Cumulative proportion")
					])], -1), J("tbody", null, [(K(!0), q(G, null, dr(E.value.bins, (e, t) => (K(), q("tr", { key: t }, [
						J("td", null, P(e.groupValue ?? "Overall"), 1),
						J("td", null, P(e.colorValue ?? ""), 1),
						J("td", null, P(L(e.lower)), 1),
						J("td", null, P(L(e.upper)), 1),
						J("td", null, P(L(e.center)), 1),
						J("td", null, P(e.count), 1),
						J("td", null, P(e.cumulativeCount), 1),
						J("td", null, P(L(e.cumulativeProportion)), 1)
					]))), 128))])])], 64)) : Vi("", !0),
					v.value ? (K(), q(G, { key: 2 }, [t[82] ||= J("h3", null, "Raw Data", -1), J("table", null, [t[81] ||= J("thead", null, [J("tr", null, [
						J("th", null, "Row ID"),
						J("th", null, "X"),
						J("th", null, "Y"),
						J("th", null, "Group"),
						J("th", null, "Color")
					])], -1), J("tbody", null, [(K(!0), q(G, null, dr(E.value.representedRows, (e) => (K(), q("tr", { key: e.rowId }, [
						J("td", null, P(e.rowId), 1),
						J("td", null, P(Oe(e.x)), 1),
						J("td", null, P(L(e.y)), 1),
						J("td", null, P(e.groupValue ?? ""), 1),
						J("td", null, P(e.colorValue ?? ""), 1)
					]))), 128))])])], 64)) : Vi("", !0)
				])])])) : Vi("", !0)
			])
		], 6));
	}
}), _c = ":host,.nicepool-shell{font-family:Inter,ui-sans-serif,system-ui,sans-serif}.nicepool-theme-dark{--np-text:#e5e7eb;--np-muted:#9ca3af;--np-shell:#111827;--np-controls:#1f2937;--np-plot:#111827;--np-border:#4b5563;--np-input:#111827;--np-input-border:#6b7280;--np-divider:#374151;--np-grip:#9ca3af;--np-hover:#1e3a5f;--np-active:#60a5fa;--np-error-text:#fecaca;--np-error-bg:#7f1d1d}.nicepool-theme-light{--np-text:#172033;--np-muted:#64748b;--np-shell:#f8fafc;--np-controls:#eef2f7;--np-plot:#fff;--np-border:#cbd5e1;--np-input:#fff;--np-input-border:#94a3b8;--np-divider:#dbe3ed;--np-grip:#64748b;--np-hover:#bfdbfe;--np-active:#2563eb;--np-error-text:#991b1b;--np-error-bg:#fee2e2}.nicepool-shell{--nicepool-control-font-size:11px;--nicepool-controls-width:290px;--nicepool-controls-height:627px;--nicepool-plot-height:620px;grid-template-columns:var(--nicepool-controls-width) 7px minmax(0, 1fr);width:100%;color:var(--np-text);background:var(--np-shell);border:1px solid var(--np-border);--lightningcss-light: ;--lightningcss-dark:initial;color-scheme:dark;border-radius:10px;display:grid;overflow:hidden}.nicepool-theme-light{--lightningcss-light:initial;--lightningcss-dark: ;color-scheme:light}.nicepool-controls{min-width:0;height:var(--nicepool-controls-height);box-sizing:border-box;background:var(--np-controls);font-size:var(--nicepool-control-font-size);flex-direction:column;align-self:start;gap:6px;padding:8px;display:flex;overflow:auto}.nicepool-controls-collapsed{padding:0;overflow:hidden}.nicepool-controls label{grid-template-columns:minmax(82px,.8fr) minmax(0,1.2fr);align-items:center;gap:6px;min-height:24px;display:grid}.nicepool-controls select,.nicepool-controls button,.nicepool-controls input{box-sizing:border-box;border:1px solid var(--np-input-border);background:var(--np-input);min-width:0;min-height:24px;color:inherit;font:inherit;border-radius:4px;padding:2px 4px}.nicepool-controls button:hover{background:var(--np-hover)}.nicepool-controls input[type=checkbox]{justify-self:start;width:16px;min-height:16px;margin:0;padding:0}.nicepool-control-disabled{opacity:.55}.nicepool-control-group{display:contents}.nicepool-inline-option{grid-template-columns:16px minmax(0,1fr);align-items:center;gap:6px;min-width:0;display:grid}.nicepool-inline-option>input[type=number],.nicepool-inline-option>select{width:100%}.nicepool-controls fieldset{border:1px solid var(--np-border);border-radius:5px;flex-direction:column;gap:4px;padding:6px;display:flex}.nicepool-controls legend{font-size:inherit}.nicepool-display-options{border:1px solid var(--np-border);background:var(--np-shell);border-radius:6px}.nicepool-display-options summary{cursor:pointer;align-items:center;gap:5px;padding:5px 6px;font-weight:650;list-style:none;display:flex}.nicepool-display-options summary::-webkit-details-marker{display:none}.nicepool-display-options summary:hover,.nicepool-display-options summary:focus-visible{background:var(--np-hover);outline:none}.nicepool-display-options-panel{border-top:1px solid var(--np-border);flex-direction:column;gap:4px;padding:3px 6px 6px;display:flex}.nicepool-control-row{grid-template-columns:1fr 1fr;gap:5px;display:grid}.nicepool-control-row>label{flex-direction:column;align-items:stretch;gap:4px;display:flex}.nicepool-plot-region{min-width:0}.nicepool-main{width:100%;min-width:0;height:var(--nicepool-plot-height);background:var(--np-plot);position:relative}.nicepool-grid{background:var(--np-border);gap:4px;display:grid}.nicepool-layout-1x1{grid-template-rows:1fr;grid-template-columns:1fr}.nicepool-layout-1x2{grid-template-rows:1fr;grid-template-columns:1fr 1fr}.nicepool-layout-2x1{grid-template-rows:1fr 1fr;grid-template-columns:1fr}.nicepool-layout-2x2{grid-template-rows:1fr 1fr;grid-template-columns:1fr 1fr}.nicepool-plot-cell{background:var(--np-plot);outline-offset:-2px;outline:2px solid #0000;min-width:0;min-height:0;position:relative}.nicepool-plot-active{outline-color:var(--np-active)}.nicepool-plot-active:after{content:\"\";z-index:5;box-sizing:border-box;border:3px solid var(--np-active);pointer-events:none;position:absolute;inset:0}.nicepool-plot-number{z-index:2;color:var(--np-muted);pointer-events:none;font-size:11px;font-weight:700;position:absolute;top:5px;left:7px}.nicepool-plot{position:absolute;inset:0}.nicepool-theme-dark .modebar{background:#111827e0!important}.nicepool-theme-dark .modebar-btn path{fill:#d1d5db!important}.nicepool-error{color:var(--np-error-text);background:var(--np-error-bg);border-radius:6px;margin:20px;padding:12px}.nicepool-empty,.nicepool-status{color:var(--np-muted)}.nicepool-empty{margin:24px}.nicepool-status{margin:0}.nicepool-splitter{background:var(--np-divider);touch-action:none;-webkit-user-select:none;user-select:none;position:relative}.nicepool-splitter:after{content:\"\";background:var(--np-grip);border-radius:999px;position:absolute}.nicepool-splitter:hover,.nicepool-splitter:focus-visible{background:var(--np-hover);outline:none}.nicepool-splitter-vertical{cursor:col-resize;width:7px}.nicepool-splitter-vertical:after{inset:35% 2px}.nicepool-splitter-horizontal{cursor:row-resize;width:100%;height:7px}.nicepool-splitter-horizontal:after{inset:2px 40%}.nicepool-summary-panel{background:var(--np-controls);border-top:1px solid var(--np-border);color:var(--np-text);font-size:var(--nicepool-control-font-size)}.nicepool-summary-panel>summary{cursor:pointer;-webkit-user-select:none;user-select:none;padding:5px 8px}.nicepool-summary-content{padding:0 8px 8px}.nicepool-summary-actions{color:var(--np-muted);align-items:center;gap:8px;margin-bottom:5px;display:flex}.nicepool-summary-actions button{border:1px solid var(--np-input-border);background:var(--np-input);min-height:24px;color:inherit;font:inherit;border-radius:4px;padding:2px 6px}.nicepool-summary-actions label{align-items:center;gap:4px;display:inline-flex}.nicepool-summary-actions input{margin:0}.nicepool-summary-table-scroll{max-height:220px;overflow:auto}.nicepool-summary-table-scroll h3{font-size:inherit;margin:7px 0 3px}.nicepool-summary-panel table{border-collapse:collapse;white-space:nowrap;width:100%}.nicepool-summary-panel th,.nicepool-summary-panel td{border:1px solid var(--np-border);text-align:right;padding:2px 5px}.nicepool-summary-panel th:first-child,.nicepool-summary-panel th:nth-child(2),.nicepool-summary-panel td:first-child,.nicepool-summary-panel td:nth-child(2){text-align:left}.nicepool-summary-panel thead th{background:var(--np-controls);position:sticky;top:0}body.nicepool-resizing{cursor:grabbing;-webkit-user-select:none;user-select:none}@media (width<=700px){.nicepool-shell{grid-template-columns:1fr}.nicepool-controls{border-bottom:1px solid #cbd5e1;height:auto;max-height:440px}.nicepool-splitter-vertical{display:none}}", vc = class extends HTMLElement {
	#e = null;
	#t = /* @__PURE__ */ V(null);
	#n = null;
	connectedCallback() {
		if (this.#e) return;
		let e = this.shadowRoot ?? this.attachShadow({ mode: "open" }), t = document.createElement("style");
		t.textContent = _c;
		let n = document.createElement("div");
		if (e.replaceChildren(t, n), this.#e = po({ render: () => da(gc, {
			ref: this.#t,
			onSelectionChange: (e) => {
				this.dispatchEvent(new CustomEvent("nicepool-selection-change", {
					detail: e,
					bubbles: !0,
					composed: !0
				}));
			},
			onDataReset: () => {
				this.dispatchEvent(new CustomEvent("nicepool-data-reset", {
					bubbles: !0,
					composed: !0
				}));
			},
			onStateChange: (e) => {
				this.dispatchEvent(new CustomEvent("nicepool-state-change", {
					detail: e,
					bubbles: !0,
					composed: !0
				}));
			},
			onPresetsChange: (e) => {
				this.dispatchEvent(new CustomEvent("nicepool-presets-change", {
					detail: e,
					bubbles: !0,
					composed: !0
				}));
			},
			onThemeChange: (e) => {
				this.dispatchEvent(new CustomEvent("nicepool-theme-change", {
					detail: e,
					bubbles: !0,
					composed: !0
				}));
			}
		}) }), this.#e.mount(n), this.#n) {
			let e = this.#n;
			this.#n = null, queueMicrotask(() => this.#t.value?.setData(e));
		}
	}
	disconnectedCallback() {
		this.#e?.unmount(), this.#e = null, this.#t.value = null;
	}
	setData(e) {
		if (!this.#t.value) {
			this.#n = e;
			return;
		}
		this.#t.value.setData(e);
	}
	setSelection(e) {
		this.#t.value?.setSelection(e);
	}
	setState(e) {
		this.#t.value?.setState(e);
	}
	getState() {
		if (!this.#t.value) throw Error("NicePool element is not connected");
		return this.#t.value.getState();
	}
	setPlotPresets(e) {
		this.#t.value?.setPlotPresets(e);
	}
	getPlotPresets() {
		return this.#t.value?.getPlotPresets() ?? [];
	}
	setTheme(e) {
		this.#t.value?.setTheme(e);
	}
	getTheme() {
		return this.#t.value?.getTheme() ?? "dark";
	}
	setPrimarySelection(e) {
		this.#t.value?.setPrimarySelection(e);
	}
	clearSelection() {
		this.#t.value?.clearSelection();
	}
	getSelection() {
		return this.#t.value?.getSelection() ?? {
			primaryRowId: null,
			selectedRowIds: []
		};
	}
	getPlotSummary() {
		return this.#t.value?.getPlotSummary() ?? null;
	}
};
//#endregion
//#region src/element/register.ts
function yc(e = "nice-pool") {
	customElements.get(e) || customElements.define(e, vc);
}
//#endregion
//#region src/element/auto-register.ts
yc();
//#endregion
