"""Reading code that is not Python: what is found, under which name, with which comment, and what calls what."""
from pathlib import Path

import pytest

from src.coding.code_graph import ParsedFile, ParsedSymbol
from src.coding.languages import LANGUAGES, read

CODE = {
    "cart.ts": ('''/** Keeps carts. */
import { a as b } from "./other";

/**
 * Adds things.
 */
export const add = (x: number, y: number): number => { return b(x); };
export class Cart<T> extends Base { save = async (id: string) => { this.load(id); }; load(id: string): void { helper(); } }
export const User = make({}); export type User = { a: 1 };
function helper() { const local = [1].find((n) => n > 1); const inner = () => add(1, 2); inner(); }
''', {"add": ("function", "const add = (x: number, y: number): number", "Adds things."), "Cart": ("class", "class Cart<T> extends Base", ""), "Cart.save": ("function", "save = async (id: string)", ""),
      "Cart.load": ("function", "load(id: string): void", ""), "User": ("constant", "const User = make({})", ""), "helper": ("function", "function helper()", ""), "helper.inner": ("function", "const inner = ()", "")},
     [("add", "b"), ("Cart.save", "self.load"), ("Cart.load", "helper"), ("helper.inner", "add"), ("helper", "inner")], "Keeps carts."),
    "cart.js": ('''exports.go = function () { run(); };
class Cart { #pay() { this.#pay(); } }
''', {"go": ("function", "exports.go = function ()", ""), "Cart": ("class", "class Cart", ""), "Cart.pay": ("function", "#pay()", "")}, [("go", "run"), ("Cart.pay", "self.pay")], ""),
    "cart.go": ('''// Package shop keeps carts.
package shop

// Store holds it.
type Store struct{ n int }

// Save writes it.
func (s *Store) Save(id string) (int, error) { s.load(); return helper(), nil }
func helper() int { local := 1; return local }

const Max = 3
''', {"Store": ("class", "type Store struct{ n int }", "Store holds it."), "Store.Save": ("function", "func (s *Store) Save(id string) (int, error)", "Save writes it."),
      "helper": ("function", "func helper() int", ""), "Max": ("constant", "const Max = 3", "")}, [("Store.Save", "self.load"), ("Store.Save", "helper")], "Package shop keeps carts."),
    "cart.rs": ('''//! Carts.
/// A store.
#[derive(Debug)]
pub struct Store<T> { n: T }
impl<T> Store<T> {
    /// Saves.
    pub fn save(&self) -> i32 { self.load(); Self::make() }
}
trait Saver { fn go(&self); }
''', {"Store": ("class", "pub struct Store<T>", "A store."), "Store.save": ("function", "pub fn save(&self) -> i32", "Saves."), "Saver": ("interface", "trait Saver", ""), "Saver.go": ("function", "fn go(&self)", "")},
     [("Store.save", "self.load"), ("Store.save", "self.make")], "Carts."),
    "Cart.java": ('''/** A cart. */
public class Cart extends Base {
  /** Saves it. */
  public int save(String id) throws IOException { load(); other.go(); return 1; }
  void load() {}
}
''', {"Cart": ("class", "public class Cart extends Base", "A cart."), "Cart.save": ("function", "public int save(String id) throws IOException", "Saves it."), "Cart.load": ("function", "void load()", "")},
     [("Cart.save", "load"), ("Cart.save", "other.go")], ""),
    "cart.c": ('''#include "cart.h"
struct cart { int n; };
/* Adds. */
static int *add(struct cart *c, int n) { helper(c); return &c->n; }
int only_said(int);
''', {"cart": ("class", "struct cart", ""), "add": ("function", "static int *add(struct cart *c, int n)", "Adds.")}, [("add", "helper")], ""),
    "cart.cpp": ('''namespace shop {
template <typename T> class Cart : public Base { public: void save() const { this->load(); } void load(); };
// Loads.
void Cart<int>::load() { helper(); }
}
''', {"Cart": ("class", "template <typename T> class Cart : public Base", ""), "Cart.save": ("function", "void save() const", ""), "Cart.load": ("function", "void Cart<int>::load()", "Loads.")},
     [("Cart.save", "self.load"), ("Cart.load", "helper")], ""),
    "Cart.cs": ('''namespace Shop;
/// <summary>
/// A cart.
/// </summary>
public class Cart : ICart {
  public async Task<int> Save(string id) { this.Load(); return 1; }
  void Load() => Helper();
}
''', {"Cart": ("class", "public class Cart : ICart", "A cart."), "Cart.Save": ("function", "public async Task<int> Save(string id)", ""), "Cart.Load": ("function", "void Load()", "")},
     [("Cart.Save", "self.Load"), ("Cart.Load", "Helper")], ""),
}


@pytest.mark.parametrize("name", CODE)
def test_what_is_found(name):
    code, things, calls, about = CODE[name]
    pf = ParsedFile(module=name, rel_path=name)
    read(pf, code.encode(), LANGUAGES[Path(name).suffix], ParsedSymbol)
    assert {s.qualname: (s.kind, s.signature, s.doc_first_line) for s in pf.symbols[1:]} == things
    assert pf.calls == calls
    assert (pf.symbols[0].kind, pf.symbols[0].doc_first_line) == ("module", about)


def test_a_file_broken_in_one_place_is_read_in_the_others():
    pf = ParsedFile(module="a.ts", rel_path="a.ts")
    read(pf, b"function good() {}\nfunction (((\nfunction alsoGood() {}\n", LANGUAGES[".ts"], ParsedSymbol)
    assert "good" in {s.qualname for s in pf.symbols}
