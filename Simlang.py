"""
SimpleLang Syntax Analyzer using Recursive Descent Parsing
Compiler Construction Course Project (CCP)

EXTENDED VERSION — now also includes a generic, user-grammar-driven
Compiler Theory Toolkit:
    • Leftmost Derivation (LMD)
    • Rightmost Derivation (RMD)
    • Left Factoring Detection
    • Left Factoring Removal
    • Ambiguous Grammar Checker
    • FIRST Set computation
    • FOLLOW Set computation
    • LL(1) Grammar Checker (FIRST/FIRST, FIRST/FOLLOW conflicts,
      left recursion, left factoring problems)

All original SimpleLang lexer/parser/test-case/menu functionality
below is UNCHANGED. The new toolkit operates on grammars typed in by
the user (separate from the SimpleLang grammar) and is exposed through
additional menu options appended to the existing menu.

EBNF Grammar:
=============
Program         → DeclarationList StatementList FunctionList

DeclarationList → { Declaration }
Declaration     → Type ID [ '=' Expression ] ';'

StatementList   → { Statement }
Statement       → Assignment
                | IfStmt
                | WhileStmt
                | ForStmt
                | FunctionCall
                | ReturnStmt

Type            → 'int' | 'bool' | 'string' | 'void'

Assignment      → ID '=' Expression ';'

Expression      → Term { ('+' | '-' | '*' | '/') Term }
Term            → NUMBER | ID | '(' Expression ')' | FunctionCallExpr | 'true' | 'false'

FunctionCallExpr → ID '(' ArgumentList ')'

Condition       → Expression RelOp Expression
RelOp           → '<' | '>' | '<=' | '>=' | '==' | '!='

IfStmt          → 'if' '(' Condition ')' Block
WhileStmt       → 'while' '(' Condition ')' Block
ForStmt         → 'for' '(' Assignment ';' Condition ';' Assignment ')' Block

Function        → Type ID '(' ParameterList ')' Block
ParameterList   → [ Parameter { ',' Parameter } ]
Parameter       → Type ID

FunctionCall    → ID '(' ArgumentList ')' ';'
ArgumentList    → [ Expression { ',' Expression } ]

ReturnStmt      → 'return' Expression ';'

Block           → '{' StatementList '}'

FunctionList    → { Function }
"""

import sys
import re
from collections import defaultdict


# ─────────────────────────────────────────────
#  TOKEN TYPES
# ─────────────────────────────────────────────
class TokenType:
    # Literals
    NUMBER      = "NUMBER"
    IDENTIFIER  = "IDENTIFIER"
    # Keywords
    INT         = "INT"
    BOOL        = "BOOL"
    STRING      = "STRING"
    VOID        = "VOID"
    IF          = "IF"
    ELSE        = "ELSE"
    FOR         = "FOR"
    WHILE       = "WHILE"
    RETURN      = "RETURN"
    TRUE        = "TRUE"
    FALSE       = "FALSE"
    # Operators
    PLUS        = "PLUS"
    MINUS       = "MINUS"
    STAR        = "STAR"
    SLASH       = "SLASH"
    ASSIGN      = "ASSIGN"
    EQ          = "EQ"
    NEQ         = "NEQ"
    LT          = "LT"
    GT          = "GT"
    LTE         = "LTE"
    GTE         = "GTE"
    AND         = "AND"
    OR          = "OR"
    # Symbols
    SEMICOLON   = "SEMICOLON"
    COMMA       = "COMMA"
    LPAREN      = "LPAREN"
    RPAREN      = "RPAREN"
    LBRACE      = "LBRACE"
    RBRACE      = "RBRACE"
    # Special
    EOF         = "EOF"
    ERROR       = "ERROR"


KEYWORDS = {
    "int":    TokenType.INT,
    "bool":   TokenType.BOOL,
    "string": TokenType.STRING,
    "void":   TokenType.VOID,
    "if":     TokenType.IF,
    "else":   TokenType.ELSE,
    "for":    TokenType.FOR,
    "while":  TokenType.WHILE,
    "return": TokenType.RETURN,
    "true":   TokenType.TRUE,
    "false":  TokenType.FALSE,
}

TYPE_KEYWORDS = {TokenType.INT, TokenType.BOOL, TokenType.STRING, TokenType.VOID}


# ─────────────────────────────────────────────
#  TOKEN CLASS
# ─────────────────────────────────────────────
class Token:
    def __init__(self, token_type: str, lexeme: str, line: int):
        self.token_type = token_type
        self.lexeme     = lexeme
        self.line       = line

    def __repr__(self):
        return f"Token({self.token_type}, {self.lexeme!r}, line={self.line})"


# ─────────────────────────────────────────────
#  LEXER
# ─────────────────────────────────────────────
class Lexer:
    def __init__(self, source: str):
        self.source        = source
        self.pos           = 0
        self.line          = 1
        self.tokens: list[Token] = []
        self.lexical_errors: list[str] = []

    # ── helpers ──────────────────────────────
    def _current(self) -> str:
        return self.source[self.pos] if self.pos < len(self.source) else ""

    def _peek(self) -> str:
        return self.source[self.pos + 1] if self.pos + 1 < len(self.source) else ""

    def _advance(self) -> str:
        ch = self.source[self.pos]
        self.pos += 1
        if ch == "\n":
            self.line += 1
        return ch

    def _add(self, token_type: str, lexeme: str, line: int):
        self.tokens.append(Token(token_type, lexeme, line))

    # ── main tokenise ─────────────────────────
    def tokenize(self) -> list[Token]:
        while self.pos < len(self.source):
            ch = self._current()

            # Whitespace
            if ch in " \t\r\n":
                self._advance()
                continue

            # Single-line comment
            if ch == "/" and self._peek() == "/":
                while self.pos < len(self.source) and self._current() != "\n":
                    self._advance()
                continue

            start_line = self.line

            # Numbers
            if ch.isdigit():
                num = ""
                while self.pos < len(self.source) and self._current().isdigit():
                    num += self._advance()
                self._add(TokenType.NUMBER, num, start_line)
                continue

            # Identifiers / Keywords
            if ch.isalpha() or ch == "_":
                ident = ""
                while self.pos < len(self.source) and (self._current().isalnum() or self._current() == "_"):
                    ident += self._advance()
                ttype = KEYWORDS.get(ident, TokenType.IDENTIFIER)
                self._add(ttype, ident, start_line)
                continue

            # Two-character operators
            if ch == "=" and self._peek() == "=":
                self._advance(); self._advance()
                self._add(TokenType.EQ, "==", start_line); continue
            if ch == "!" and self._peek() == "=":
                self._advance(); self._advance()
                self._add(TokenType.NEQ, "!=", start_line); continue
            if ch == "<" and self._peek() == "=":
                self._advance(); self._advance()
                self._add(TokenType.LTE, "<=", start_line); continue
            if ch == ">" and self._peek() == "=":
                self._advance(); self._advance()
                self._add(TokenType.GTE, ">=", start_line); continue
            if ch == "&" and self._peek() == "&":
                self._advance(); self._advance()
                self._add(TokenType.AND, "&&", start_line); continue
            if ch == "|" and self._peek() == "|":
                self._advance(); self._advance()
                self._add(TokenType.OR, "||", start_line); continue

            # Single-character tokens
            single = {
                "+": TokenType.PLUS,    "-": TokenType.MINUS,
                "*": TokenType.STAR,    "/": TokenType.SLASH,
                "=": TokenType.ASSIGN,  "<": TokenType.LT,
                ">": TokenType.GT,      ";": TokenType.SEMICOLON,
                ",": TokenType.COMMA,   "(": TokenType.LPAREN,
                ")": TokenType.RPAREN,  "{": TokenType.LBRACE,
                "}": TokenType.RBRACE,
            }
            if ch in single:
                self._add(single[ch], ch, start_line)
                self._advance()
                continue

            # Unknown character
            self.lexical_errors.append(
                f"Lexical Error at line {start_line}: Unknown character '{ch}'"
            )
            self._advance()

        self._add(TokenType.EOF, "EOF", self.line)
        return self.tokens

    # ── display ───────────────────────────────
    def print_token_table(self):
        print("\n" + "=" * 60)
        print("  TOKEN TABLE")
        print("=" * 60)
        print(f"  {'Line':<6} {'Token Type':<20} {'Lexeme'}")
        print("-" * 60)
        for tok in self.tokens:
            if tok.token_type == TokenType.EOF:
                continue
            print(f"  {tok.line:<6} {tok.token_type:<20} {tok.lexeme}")
        print("-" * 60)
        non_eof = [t for t in self.tokens if t.token_type != TokenType.EOF]
        print(f"  Total Tokens: {len(non_eof)}")
        print("=" * 60)

        if self.lexical_errors:
            print("\n  LEXICAL ERRORS:")
            for err in self.lexical_errors:
                print(f"  {err}")


# ─────────────────────────────────────────────
#  PARSER
# ─────────────────────────────────────────────
class Parser:
    def __init__(self, tokens: list[Token]):
        self.tokens  = tokens
        self.pos     = 0
        self.errors: list[str] = []
        # statistics
        self.stat_declarations  = 0
        self.stat_assignments   = 0
        self.stat_functions     = 0
        self.stat_function_calls= 0
        self.stat_if_stmts      = 0
        self.stat_while_loops   = 0
        self.stat_for_loops     = 0
        self.stat_returns       = 0

    # ── token helpers ────────────────────────
    def _current(self) -> Token:
        return self.tokens[self.pos]

    def _peek_type(self) -> str:
        return self._current().token_type

    def _match(self, *types) -> bool:
        return self._peek_type() in types

    def _advance(self) -> Token:
        tok = self.tokens[self.pos]
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def _expect(self, token_type: str, error_msg: str) -> Token | None:
        if self._peek_type() == token_type:
            return self._advance()
        self._error(error_msg)
        return None

    def _error(self, msg: str):
        tok = self._current()
        self.errors.append(f"Syntax Error at line {tok.line}: {msg}")

    # ── synchronise after errors ─────────────
    def _sync(self, *stop_types):
        """Advance until we find one of the stop tokens or EOF."""
        while self._peek_type() not in (TokenType.EOF, *stop_types):
            self._advance()

    # ─────────────────────────────────────────
    #  GRAMMAR RULES
    # ─────────────────────────────────────────

    def parse_program(self):
        """Program → DeclarationList StatementList FunctionList"""
        self._parse_declaration_list()
        self._parse_statement_list()
        self._parse_function_list()
        if self._peek_type() != TokenType.EOF:
            self._error(f"Unexpected token '{self._current().lexeme}' at end of program")

    # ── declarations ─────────────────────────
    def _is_type(self) -> bool:
        return self._peek_type() in TYPE_KEYWORDS

    def _parse_declaration_list(self):
        """DeclarationList → { Declaration }"""
        while self._is_type() and self._lookahead_is_decl():
            self._parse_declaration()

    def _lookahead_is_decl(self) -> bool:
        """
        Look two tokens ahead: Type ID ; | Type ID = ... → declaration
        Type ID ( ...                                      → function (don't consume)
        """
        save = self.pos
        self._advance()  # skip Type
        if self._peek_type() != TokenType.IDENTIFIER:
            self.pos = save
            return False
        self._advance()  # skip ID
        next_type = self._peek_type()
        self.pos = save
        return next_type in (TokenType.SEMICOLON, TokenType.ASSIGN)

    def _parse_declaration(self):
        """Declaration → Type ID [ '=' Expression ] ';'"""
        self._advance()          # consume Type
        self._expect(TokenType.IDENTIFIER, "Expected identifier after type in declaration")
        if self._match(TokenType.ASSIGN):
            self._advance()      # consume '='
            self._parse_expression()
        if not self._match(TokenType.SEMICOLON):
            self._error("Missing ';' after declaration")
        else:
            self._advance()
        self.stat_declarations += 1

    # ── statement list ───────────────────────
    def _parse_statement_list(self):
        """StatementList → { Statement }"""
        while not self._match(TokenType.EOF, TokenType.RBRACE):
            if self._is_type() and not self._lookahead_is_decl():
                # Looks like a function definition starting — stop here
                break
            if self._is_type():
                self._parse_declaration()
            elif self._match(TokenType.IF):
                self._parse_if_stmt()
            elif self._match(TokenType.WHILE):
                self._parse_while_stmt()
            elif self._match(TokenType.FOR):
                self._parse_for_stmt()
            elif self._match(TokenType.RETURN):
                self._parse_return_stmt()
            elif self._match(TokenType.IDENTIFIER):
                self._parse_assign_or_call()
            else:
                self._error(f"Unexpected token '{self._current().lexeme}'")
                self._advance()

    def _parse_assign_or_call(self):
        """
        Peek: ID '(' → FunctionCall
              ID '=' → Assignment
        """
        save = self.pos
        id_tok = self._advance()   # consume ID
        if self._match(TokenType.LPAREN):
            self.pos = save
            self._parse_function_call_stmt()
        elif self._match(TokenType.ASSIGN):
            self.pos = save
            self._parse_assignment()
        else:
            self._error(f"Expected '=' or '(' after identifier '{id_tok.lexeme}'")
            self._sync(TokenType.SEMICOLON, TokenType.RBRACE)
            if self._match(TokenType.SEMICOLON):
                self._advance()

    # ── assignment ───────────────────────────
    def _parse_assignment(self):
        """Assignment → ID '=' Expression ';'"""
        self._expect(TokenType.IDENTIFIER, "Expected identifier in assignment")
        self._expect(TokenType.ASSIGN, "Expected '=' in assignment")
        self._parse_expression()
        if not self._match(TokenType.SEMICOLON):
            self._error("Missing ';' after assignment")
        else:
            self._advance()
        self.stat_assignments += 1

    # ── expression ───────────────────────────
    def _parse_expression(self):
        """Expression → Term { ('+' | '-' | '*' | '/') Term }"""
        self._parse_term()
        while self._match(TokenType.PLUS, TokenType.MINUS, TokenType.STAR, TokenType.SLASH):
            self._advance()
            self._parse_term()

    def _parse_term(self):
        """Term → NUMBER | 'true' | 'false' | ID ['(' ArgumentList ')'] | '(' Expression ')'"""
        if self._match(TokenType.NUMBER):
            self._advance()
        elif self._match(TokenType.TRUE, TokenType.FALSE):
            self._advance()
        elif self._match(TokenType.IDENTIFIER):
            id_tok = self._advance()
            if self._match(TokenType.LPAREN):
                # Inline function call expression
                self._advance()  # '('
                self._parse_argument_list()
                self._expect(TokenType.RPAREN, f"Expected ')' after arguments in call to '{id_tok.lexeme}'")
                self.stat_function_calls += 1
        elif self._match(TokenType.LPAREN):
            self._advance()
            self._parse_expression()
            self._expect(TokenType.RPAREN, "Expected ')' after expression")
        else:
            self._error(f"Invalid expression: unexpected token '{self._current().lexeme}'")

    # ── condition ────────────────────────────
    def _parse_condition(self):
        """Condition → Expression RelOp Expression"""
        self._parse_expression()
        rel_ops = {
            TokenType.LT, TokenType.GT, TokenType.LTE,
            TokenType.GTE, TokenType.EQ, TokenType.NEQ,
        }
        if not self._match(*rel_ops):
            self._error(
                f"Expected relational operator (<, >, <=, >=, ==, !=) but got '{self._current().lexeme}'"
            )
        else:
            self._advance()
        self._parse_expression()

    # ── block ────────────────────────────────
    def _parse_block(self):
        """Block → '{' StatementList '}'"""
        if not self._match(TokenType.LBRACE):
            self._error("Expected '{' to start block")
            return
        self._advance()
        self._parse_statement_list()
        if not self._match(TokenType.RBRACE):
            self._error("Missing closing brace '}'")
        else:
            self._advance()

    # ── if statement ─────────────────────────
    def _parse_if_stmt(self):
        """IfStmt → 'if' '(' Condition ')' Block [ 'else' Block ]"""
        self._advance()   # 'if'
        self._expect(TokenType.LPAREN, "Expected '(' after 'if'")
        self._parse_condition()
        self._expect(TokenType.RPAREN, "Expected ')' after if condition")
        self._parse_block()
        if self._match(TokenType.ELSE):
            self._advance()
            self._parse_block()
        self.stat_if_stmts += 1

    # ── while statement ──────────────────────
    def _parse_while_stmt(self):
        """WhileStmt → 'while' '(' Condition ')' Block"""
        self._advance()   # 'while'
        self._expect(TokenType.LPAREN, "Expected '(' after 'while'")
        self._parse_condition()
        self._expect(TokenType.RPAREN, "Expected ')' after while condition")
        self._parse_block()
        self.stat_while_loops += 1

    # ── for statement ────────────────────────
    def _parse_for_stmt(self):
        """ForStmt → 'for' '(' ForAssign ';' Condition ';' ForAssign ')' Block"""
        self._advance()   # 'for'
        self._expect(TokenType.LPAREN, "Expected '(' after 'for'")
        # Init assignment (ID = Expression) — does NOT consume trailing ';'
        self._parse_for_assign()
        self._expect(TokenType.SEMICOLON, "Expected ';' after for-loop init")
        # Condition
        self._parse_condition()
        self._expect(TokenType.SEMICOLON, "Expected ';' after for-loop condition")
        # Update assignment — does NOT consume trailing token
        self._parse_for_assign()
        self._expect(TokenType.RPAREN, "Expected ')' after for-loop header")
        self._parse_block()
        self.stat_for_loops += 1

    def _parse_for_assign(self):
        """ForAssign → ID '=' Expression  (no trailing ';')"""
        self._expect(TokenType.IDENTIFIER, "Expected identifier in for-loop assignment")
        self._expect(TokenType.ASSIGN, "Expected '=' in for-loop assignment")
        self._parse_expression()
        self.stat_assignments += 1

    # ── function call statement ───────────────
    def _parse_function_call_stmt(self):
        """FunctionCall → ID '(' ArgumentList ')' ';'"""
        id_tok = self._advance()   # ID
        self._expect(TokenType.LPAREN, f"Expected '(' after function name '{id_tok.lexeme}'")
        self._parse_argument_list()
        self._expect(TokenType.RPAREN, f"Expected ')' after arguments in call to '{id_tok.lexeme}'")
        if not self._match(TokenType.SEMICOLON):
            self._error(f"Missing ';' after function call to '{id_tok.lexeme}'")
        else:
            self._advance()
        self.stat_function_calls += 1

    # ── argument list ────────────────────────
    def _parse_argument_list(self):
        """ArgumentList → [ Expression { ',' Expression } ]"""
        if self._match(TokenType.RPAREN):
            return
        self._parse_expression()
        while self._match(TokenType.COMMA):
            self._advance()
            self._parse_expression()

    # ── return statement ─────────────────────
    def _parse_return_stmt(self):
        """ReturnStmt → 'return' Expression ';'"""
        self._advance()   # 'return'
        self._parse_expression()
        if not self._match(TokenType.SEMICOLON):
            self._error("Missing ';' after return statement")
        else:
            self._advance()
        self.stat_returns += 1

    # ── function list ────────────────────────
    def _parse_function_list(self):
        """FunctionList → { Function }"""
        while self._is_type() and self._peek_type() != TokenType.EOF:
            if not self._lookahead_is_function():
                self._error(f"Invalid function declaration at line {self._current().line}")
                self._sync(TokenType.RBRACE, TokenType.EOF)
                if self._match(TokenType.RBRACE):
                    self._advance()
                continue
            self._parse_function()

    def _lookahead_is_function(self) -> bool:
        """Type ID '(' → function"""
        save = self.pos
        self._advance()   # Type
        if self._peek_type() != TokenType.IDENTIFIER:
            self.pos = save
            return False
        self._advance()   # ID
        result = self._peek_type() == TokenType.LPAREN
        self.pos = save
        return result

    def _parse_function(self):
        """Function → Type ID '(' ParameterList ')' Block"""
        self._advance()   # Type
        name_tok = self._expect(TokenType.IDENTIFIER, "Expected function name after type")
        fname = name_tok.lexeme if name_tok else "<unknown>"
        if not self._match(TokenType.LPAREN):
            self._error(f"Expected '(' after function name '{fname}'")
            self._sync(TokenType.RBRACE, TokenType.EOF)
            return
        self._advance()   # '('
        self._parse_parameter_list()
        self._expect(TokenType.RPAREN, f"Expected ')' after parameter list of '{fname}'")
        self._parse_block()
        self.stat_functions += 1

    # ── parameter list ───────────────────────
    def _parse_parameter_list(self):
        """ParameterList → [ Parameter { ',' Parameter } ]"""
        if self._match(TokenType.RPAREN):
            return
        if not self._is_type():
            if not self._match(TokenType.RPAREN):
                self._error(f"Expected type in parameter list, got '{self._current().lexeme}'")
            return
        self._parse_parameter()
        while self._match(TokenType.COMMA):
            self._advance()
            if not self._is_type():
                self._error(f"Expected type in parameter, got '{self._current().lexeme}'")
                break
            self._parse_parameter()

    def _parse_parameter(self):
        """Parameter → Type ID"""
        self._advance()   # Type
        self._expect(TokenType.IDENTIFIER, "Expected parameter name after type")


# ═════════════════════════════════════════════════════════════════════════
#  NEW FEATURE TOOLKIT  (does not touch Lexer / Parser / analyse() above)
#
#  Everything below operates on a GENERIC, USER-SUPPLIED GRAMMAR, separate
#  from the fixed SimpleLang grammar that the Lexer/Parser above use.
#  This lets a student type in ANY small CFG (e.g. S -> aA | bB ...) and
#  explore Leftmost/Rightmost derivations, Left Factoring, Ambiguity, and
#  LL(1) analysis on it — exactly like a textbook compiler-theory exercise.
# ═════════════════════════════════════════════════════════════════════════

EPSILON = "ε"     # symbol used to denote the empty string in a production
END_MARK = "$"    # end-of-input marker used in FOLLOW sets


# ─────────────────────────────────────────────
#  GRAMMAR  (parses user-typed productions into a dict structure)
# ─────────────────────────────────────────────
class Grammar:
    """
    Represents a context-free grammar entered by the user as plain text.

    Expected input format (one production per line):
        S -> a A B | b
        A -> c | ε
        B -> d

    Internally stored as:
        { "S": [["a","A","B"], ["b"]],
          "A": [["c"], ["ε"]],
          "B": [["d"]] }

    Convention used throughout this toolkit:
        • A symbol is a NON-TERMINAL if it starts with an uppercase letter.
        • Every other symbol (lowercase letters, digits, punctuation like
          '+', '(', ')', 'id', 'num', etc.) is treated as a TERMINAL.
        • 'ε' or 'eps' or 'epsilon' (case-insensitive) all mean the empty
          string and are normalised to the single symbol 'ε'.
    """

    def __init__(self, text: str):
        self.raw_text = text
        self.productions: dict[str, list[list[str]]] = {}
        self.start_symbol: str | None = None
        self.parse_errors: list[str] = []
        self._parse(text)

    # ── parsing user grammar text ─────────────────────────────────────────
    def _normalise_symbol(self, sym: str) -> str:
        """Treat ε / eps / epsilon / E (case-insensitive) as empty string."""
        if sym.lower() in ("ε", "eps", "epsilon"):
            return EPSILON
        return sym

    def _parse(self, text: str):
        """
        Reads productions line by line.
        Each line must look like:  LHS -> alt1 | alt2 | ...
        Each alternative is a space-separated list of symbols.
        """
        line_no = 0
        for raw_line in text.splitlines():
            line_no += 1
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue   # skip blank lines / comments

            if "->" not in line and "→" not in line:
                self.parse_errors.append(
                    f"Grammar Error at line {line_no}: missing '->' in '{line}'"
                )
                continue

            arrow = "->" if "->" in line else "→"
            lhs_part, rhs_part = line.split(arrow, 1)
            lhs = lhs_part.strip()

            if not lhs:
                self.parse_errors.append(
                    f"Grammar Error at line {line_no}: missing left-hand side"
                )
                continue

            if self.start_symbol is None:
                self.start_symbol = lhs   # first LHS seen = start symbol

            alt_strings = rhs_part.split("|")
            alts: list[list[str]] = []
            for alt_str in alt_strings:
                symbols = [self._normalise_symbol(s) for s in alt_str.strip().split()]
                if not symbols:
                    symbols = [EPSILON]
                alts.append(symbols)

            if lhs in self.productions:
                self.productions[lhs].extend(alts)   # merge multiple lines for same LHS
            else:
                self.productions[lhs] = alts

    # ── helpers ───────────────────────────────────────────────────────────
    def is_nonterminal(self, sym: str) -> bool:
        return bool(sym) and sym[0].isupper()

    def is_valid(self) -> bool:
        return len(self.parse_errors) == 0 and len(self.productions) > 0

    def all_terminals(self) -> set[str]:
        terms = set()
        for alts in self.productions.values():
            for alt in alts:
                for sym in alt:
                    if sym != EPSILON and not self.is_nonterminal(sym):
                        terms.add(sym)
        return terms

    def all_nonterminals(self) -> list[str]:
        return list(self.productions.keys())

    # ── display ───────────────────────────────────────────────────────────
    def print_grammar(self, title: str = "GRAMMAR"):
        print(f"\n  ----- {title} -----")
        for lhs, alts in self.productions.items():
            rhs = "  |  ".join(" ".join(alt) for alt in alts)
            print(f"  {lhs} -> {rhs}")
        if self.parse_errors:
            print("\n  GRAMMAR ERRORS:")
            for e in self.parse_errors:
                print(f"  {e}")


# ─────────────────────────────────────────────
#  DERIVATION ENGINE  (LMD / RMD)
# ─────────────────────────────────────────────
class DerivationEngine:
    """
    Performs Leftmost Derivation (LMD) and Rightmost Derivation (RMD)
    of a target string from a grammar's start symbol, using simple
    backtracking search over the grammar's productions.

    Algorithm (for LMD):
        1. Start with sentential form = [start_symbol].
        2. Repeat:
             a. Find the LEFTMOST non-terminal in the sentential form.
             b. Try each production for that non-terminal in order.
             c. Replace it and check whether the resulting sentential
                form is still a *possible prefix/match* of the target
                string (terminals produced so far must match).
             d. Recurse; backtrack if a dead end is reached.
        3. Stop when the sentential form is all terminals.
           If it equals the target string -> success.

    RMD is identical except the RIGHTMOST non-terminal is expanded
    at each step.
    """

    MAX_STEPS = 60   # safety limit to avoid runaway recursion on bad grammars

    def __init__(self, grammar: Grammar):
        self.grammar = grammar

    # ── shared utility ───────────────────────────────────────────────────
    def _terminal_string(self, form: list[str]) -> list[str]:
        """Return the symbols of `form` with EPSILON removed (for matching)."""
        return [s for s in form if s != EPSILON]

    def _relaxed_match(self, form: list[str], target: list[str]) -> bool:
        """
        Feasibility check: the terminals appearing in `form`, read
        left to right, must occur as a subsequence of `target` (also
        left to right). This allows non-terminals to later expand and
        fill in the gaps, while pruning clearly-impossible branches.
        """
        terms = [s for s in form if not self.grammar.is_nonterminal(s) and s != EPSILON]
        ti = 0
        for sym in terms:
            found = False
            while ti < len(target):
                if target[ti] == sym:
                    ti += 1
                    found = True
                    break
                ti += 1
            if not found:
                return False
        return True

    # ── LEFTMOST DERIVATION ──────────────────────────────────────────────
    def leftmost_derivation(self, target_string: str):
        """
        Returns (success: bool, steps: list[list[str]]) where `steps` is
        the sequence of sentential forms from start symbol to target.
        """
        target = target_string.split()
        if not target:
            target = list(target_string)   # fall back to char-by-char

        start = [self.grammar.start_symbol]
        steps_taken = [start]
        result = self._lmd_search(start, target, steps_taken, depth=0)
        return result, steps_taken if result else [start]

    def _lmd_search(self, form, target, steps_taken, depth):
        if depth > self.MAX_STEPS:
            return False

        # locate leftmost non-terminal
        idx = None
        for i, sym in enumerate(form):
            if self.grammar.is_nonterminal(sym):
                idx = i
                break

        if idx is None:
            # fully terminal sentential form -> compare with target
            final = self._terminal_string(form)
            return final == target

        nt = form[idx]
        for alt in self.grammar.productions.get(nt, []):
            new_form = form[:idx] + alt + form[idx+1:]
            new_form = [s for s in new_form if s != EPSILON]
            if not new_form:
                new_form = [EPSILON]
            if not self._relaxed_match(new_form, target):
                continue
            steps_taken.append(new_form)
            if self._lmd_search(new_form, target, steps_taken, depth + 1):
                return True
            steps_taken.pop()
        return False

    # ── RIGHTMOST DERIVATION ─────────────────────────────────────────────
    def rightmost_derivation(self, target_string: str):
        target = target_string.split()
        if not target:
            target = list(target_string)

        start = [self.grammar.start_symbol]
        steps_taken = [start]
        result = self._rmd_search(start, target, steps_taken, depth=0)
        return result, steps_taken if result else [start]

    def _rmd_search(self, form, target, steps_taken, depth):
        if depth > self.MAX_STEPS:
            return False

        # locate rightmost non-terminal
        idx = None
        for i in range(len(form) - 1, -1, -1):
            if self.grammar.is_nonterminal(form[i]):
                idx = i
                break

        if idx is None:
            final = self._terminal_string(form)
            return final == target

        nt = form[idx]
        for alt in self.grammar.productions.get(nt, []):
            new_form = form[:idx] + alt + form[idx+1:]
            new_form = [s for s in new_form if s != EPSILON]
            if not new_form:
                new_form = [EPSILON]
            if not self._relaxed_match(new_form, target):
                continue
            steps_taken.append(new_form)
            if self._rmd_search(new_form, target, steps_taken, depth + 1):
                return True
            steps_taken.pop()
        return False

    # ── display ───────────────────────────────────────────────────────────
    @staticmethod
    def print_derivation(title: str, success: bool, steps: list, target: str):
        print(f"\n  ===== {title} =====")
        if success:
            arrow_chain = "  =>  ".join(" ".join(step) for step in steps)
            print(f"  {arrow_chain}")
            print(f"\n  Target string '{target}' WAS successfully derived.")
        else:
            print(f"  Could not derive '{target}' from the grammar's start symbol.")
            print(f"  (No valid derivation sequence found within search limits.)")


# ─────────────────────────────────────────────
#  LEFT FACTORING  (Checker + Removal)
# ─────────────────────────────────────────────
class LeftFactoring:
    """
    LEFT FACTORING CHECK
    ---------------------
    For each non-terminal A with productions A -> α1 | α2 | ... | αn,
    we look for the longest common prefix shared by 2 or more of the
    alternatives. If such a prefix exists (length >= 1 symbol), left
    factoring is REQUIRED for that non-terminal.

    LEFT FACTORING REMOVAL
    -----------------------
    If A -> αβ1 | αβ2 | ... | αβk | γ1 | γ2 ... (where α is the longest
    common prefix among some alternatives), we rewrite it as:
        A  -> α A' | γ1 | γ2 | ...
        A' -> β1 | β2 | ... | βk
    A fresh non-terminal name (A', A'', ...) is generated for each
    factored group, repeating until no common prefixes remain.
    """

    def __init__(self, grammar: Grammar):
        self.grammar = grammar
        self.common_prefixes: dict[str, list[str]] = {}   # NT -> prefix symbols

    # ── common-prefix detection ─────────────────────────────────────────
    @staticmethod
    def _common_prefix(a: list[str], b: list[str]) -> list[str]:
        prefix = []
        for x, y in zip(a, b):
            if x == y:
                prefix.append(x)
            else:
                break
        return prefix

    def check(self) -> bool:
        """
        Returns True if ANY non-terminal in the grammar requires left
        factoring (i.e. has 2+ alternatives sharing a common prefix).
        Populates self.common_prefixes with the longest prefix found
        per non-terminal that needs factoring.
        """
        needs_factoring = False
        for nt, alts in self.grammar.productions.items():
            best_prefix: list[str] = []
            for i in range(len(alts)):
                for j in range(i + 1, len(alts)):
                    p = self._common_prefix(alts[i], alts[j])
                    if len(p) > len(best_prefix):
                        best_prefix = p
            if best_prefix:
                self.common_prefixes[nt] = best_prefix
                needs_factoring = True
        return needs_factoring

    def print_check_report(self):
        print("\n  ===== LEFT FACTORING CHECK =====")
        if not self.common_prefixes:
            self.check()
        if self.common_prefixes:
            for nt, prefix in self.common_prefixes.items():
                prefix_str = " ".join(prefix)
                print(f"  Non-Terminal '{nt}':  Common Prefix Found: \"{prefix_str}\"")
            print("\n  LEFT FACTORING REQUIRED")
        else:
            print("  No common prefixes found among any productions.")
            print("\n  NO LEFT FACTORING REQUIRED")

    # ── removal / transformation ─────────────────────────────────────────
    def remove(self) -> "Grammar":
        """
        Produces a NEW Grammar object with left factoring applied
        repeatedly until no non-terminal has alternatives sharing a
        common prefix of length >= 1.
        """
        # Work on a plain dict copy so we don't mutate the original grammar
        working: dict[str, list[list[str]]] = {
            nt: [list(alt) for alt in alts] for nt, alts in self.grammar.productions.items()
        }
        counter = defaultdict(int)   # how many primes we've used per base name

        changed = True
        while changed:
            changed = False
            for nt in list(working.keys()):
                alts = working[nt]
                best_prefix: list[str] = []
                for i in range(len(alts)):
                    for j in range(i + 1, len(alts)):
                        p = self._common_prefix(alts[i], alts[j])
                        if len(p) > len(best_prefix):
                            best_prefix = p
                if not best_prefix:
                    continue   # this non-terminal is already factored

                # Partition alternatives into "shares the prefix" vs "doesn't"
                sharing  = [alt for alt in alts if alt[:len(best_prefix)] == best_prefix]
                others   = [alt for alt in alts if alt[:len(best_prefix)] != best_prefix]

                # Generate a fresh non-terminal name, e.g. A -> A'  -> A''
                counter[nt] += 1
                new_nt = nt + ("'" * counter[nt])
                while new_nt in working:
                    counter[nt] += 1
                    new_nt = nt + ("'" * counter[nt])

                tails = []
                for alt in sharing:
                    tail = alt[len(best_prefix):]
                    tails.append(tail if tail else [EPSILON])

                working[nt] = others + [best_prefix + [new_nt]]
                working[new_nt] = tails
                changed = True
                break   # restart scan since dict changed

        factored = Grammar("")   # build an empty Grammar then inject productions
        factored.productions = working
        factored.start_symbol = self.grammar.start_symbol
        return factored


# ─────────────────────────────────────────────
#  AMBIGUOUS GRAMMAR CHECKER
# ─────────────────────────────────────────────
class AmbiguityChecker:
    """
    A grammar is AMBIGUOUS if some string in its language has more than
    one distinct leftmost derivation (equivalently, more than one
    parse tree).

    Practical approach used here (suitable for small student grammars):
        1. Enumerate ALL leftmost derivations of the target string up
           to a bounded search depth (not just the first one found).
        2. If 2 or more *distinct* derivation sequences are found that
           both yield the target string, the grammar is ambiguous
           (at least with respect to that string).
        3. If exactly one is found, it appears unambiguous for that
           string (a full proof would require checking every string in
           the language, which is undecidable in general — we state
           this caveat in the explanation).
    """

    MAX_STEPS = 40
    MAX_DERIVATIONS_TO_FIND = 2   # we only need to know if there's >1

    def __init__(self, grammar: Grammar):
        self.grammar = grammar
        self.found_derivations: list = []

    def _relaxed_match(self, form, target) -> bool:
        terms = [s for s in form if not self.grammar.is_nonterminal(s) and s != EPSILON]
        ti = 0
        for sym in terms:
            found = False
            while ti < len(target):
                if target[ti] == sym:
                    ti += 1
                    found = True
                    break
                ti += 1
            if not found:
                return False
        return True

    def _search(self, form, target, steps_taken, depth):
        if len(self.found_derivations) >= self.MAX_DERIVATIONS_TO_FIND:
            return
        if depth > self.MAX_STEPS:
            return

        idx = None
        for i, sym in enumerate(form):
            if self.grammar.is_nonterminal(sym):
                idx = i
                break

        if idx is None:
            final = [s for s in form if s != EPSILON]
            if final == target:
                self.found_derivations.append(list(steps_taken))
            return

        nt = form[idx]
        for alt in self.grammar.productions.get(nt, []):
            new_form = form[:idx] + alt + form[idx+1:]
            new_form = [s for s in new_form if s != EPSILON]
            if not new_form:
                new_form = [EPSILON]
            if not self._relaxed_match(new_form, target):
                continue
            steps_taken.append(new_form)
            self._search(new_form, target, steps_taken, depth + 1)
            steps_taken.pop()
            if len(self.found_derivations) >= self.MAX_DERIVATIONS_TO_FIND:
                return

    def check(self, target_string: str):
        target = target_string.split()
        if not target:
            target = list(target_string)
        self.found_derivations = []
        start = [self.grammar.start_symbol]
        self._search(start, target, [start], depth=0)
        is_ambiguous = len(self.found_derivations) > 1
        return is_ambiguous, self.found_derivations

    def print_report(self, target_string: str):
        is_ambiguous, derivations = self.check(target_string)
        print("\n  ===== AMBIGUOUS GRAMMAR CHECK =====")
        print(f"  Target String: '{target_string}'")
        if not derivations:
            print("\n  Could not derive this string from the grammar at all.")
            print("  (Cannot determine ambiguity for a string outside the language.)")
            return

        for i, deriv in enumerate(derivations, 1):
            chain = "  =>  ".join(" ".join(step) for step in deriv)
            print(f"\n  Derivation {i}:")
            print(f"  {chain}")

        if is_ambiguous:
            print("\n  Grammar appears Ambiguous")
            print("  Reason: At least 2 distinct leftmost derivations were found")
            print("  that both produce the same string. This means the string has")
            print("  more than one parse tree, which is the definition of ambiguity.")
        else:
            print("\n  Grammar appears Non-Ambiguous")
            print("  Reason: Only one leftmost derivation was found for this string")
            print("  within the search depth used. (Note: checking a single string")
            print("  cannot formally PROVE non-ambiguity for the whole grammar —")
            print("  that would require checking every string in the language —")
            print("  but no second derivation was found for this test string.)")


# ─────────────────────────────────────────────
#  FIRST / FOLLOW SET COMPUTATION
# ─────────────────────────────────────────────
class FirstFollow:
    """
    Computes FIRST and FOLLOW sets for every non-terminal in a
    user-supplied Grammar, using the standard fixed-point algorithms
    taught in compiler-construction courses:

    FIRST(α):
        • If α is a terminal a, FIRST(α) = {a}.
        • If α -> ε, add ε to FIRST(α).
        • If α = Y1 Y2 ... Yk, add FIRST(Y1) - {ε}; if ε ∈ FIRST(Y1)
          also add FIRST(Y2) - {ε}, and so on; if ε is in FIRST(Yi)
          for ALL i, add ε to FIRST(α).

    FOLLOW(A):
        • FOLLOW(start_symbol) always contains $ (end of input).
        • If A -> αBβ, everything in FIRST(β) except ε is in FOLLOW(B).
        • If A -> αBβ and ε ∈ FIRST(β) (or β is empty), then
          everything in FOLLOW(A) is also in FOLLOW(B).
    """

    def __init__(self, grammar: Grammar):
        self.grammar = grammar
        self.first:  dict = {nt: set() for nt in grammar.productions}
        self.follow: dict = {nt: set() for nt in grammar.productions}
        self._compute_first()
        self._compute_follow()

    # ── FIRST of an arbitrary symbol string ─────────────────────────────
    def first_of_sequence(self, seq: list) -> set:
        result = set()
        for sym in seq:
            if sym == EPSILON:
                result.add(EPSILON)
                return result
            if not self.grammar.is_nonterminal(sym):
                result.add(sym)
                return result
            result |= (self.first.get(sym, set()) - {EPSILON})
            if EPSILON not in self.first.get(sym, set()):
                return result
        result.add(EPSILON)
        return result

    def _compute_first(self):
        changed = True
        while changed:
            changed = False
            for nt, alts in self.grammar.productions.items():
                for alt in alts:
                    before = len(self.first[nt])
                    if alt == [EPSILON]:
                        self.first[nt].add(EPSILON)
                    else:
                        self.first[nt] |= self.first_of_sequence(alt)
                    if len(self.first[nt]) != before:
                        changed = True

    def _compute_follow(self):
        if self.grammar.start_symbol:
            self.follow[self.grammar.start_symbol].add(END_MARK)

        changed = True
        while changed:
            changed = False
            for nt, alts in self.grammar.productions.items():
                for alt in alts:
                    for i, sym in enumerate(alt):
                        if sym not in self.follow:   # not a tracked non-terminal
                            continue
                        rest = alt[i+1:]
                        trailer = self.first_of_sequence(rest) if rest else {EPSILON}
                        before = len(self.follow[sym])
                        self.follow[sym] |= (trailer - {EPSILON})
                        if EPSILON in trailer:
                            self.follow[sym] |= self.follow[nt]
                        if len(self.follow[sym]) != before:
                            changed = True

    def print_sets(self):
        print("\n  ===== FIRST AND FOLLOW SETS =====")
        for nt in self.grammar.productions:
            fs = "{ " + ", ".join(sorted(self.first[nt])) + " }"
            print(f"  FIRST({nt}) = {fs}")
        print()
        for nt in self.grammar.productions:
            fw = "{ " + ", ".join(sorted(self.follow[nt])) + " }"
            print(f"  FOLLOW({nt}) = {fw}")


# ─────────────────────────────────────────────
#  LL(1) GRAMMAR CHECKER
# ─────────────────────────────────────────────
class LL1Checker:
    """
    Determines whether a grammar is LL(1) by checking, for every
    non-terminal A with alternatives α1, α2, ..., αn:

        1. FIRST/FIRST conflict:
           FIRST(αi) ∩ FIRST(αj) ≠ ∅ for some i ≠ j.

        2. FIRST/FOLLOW conflict:
           If ε ∈ FIRST(αi) for some i, then FIRST(αj) of some other
           alternative overlapping FOLLOW(A) signals a conflict —
           the parser would not know whether to expand αi (and let A
           "vanish") or match a token belonging to αj.

    Also separately flags:
        • Left Recursion          (A -> A α directly)
        • Left Factoring problems (common prefixes among alternatives,
          reusing the LeftFactoring checker above)
    """

    def __init__(self, grammar: Grammar, ff: FirstFollow):
        self.grammar = grammar
        self.ff = ff
        self.conflicts: list[str] = []
        self.has_left_recursion = False
        self.has_left_factoring_issue = False

    def _check_left_recursion(self):
        for nt, alts in self.grammar.productions.items():
            for alt in alts:
                if alt and alt[0] == nt:
                    self.has_left_recursion = True
                    self.conflicts.append(
                        f"Left Recursion detected: {nt} -> {' '.join(alt)} "
                        f"(starts with itself)"
                    )

    def _check_left_factoring(self):
        lf = LeftFactoring(self.grammar)
        if lf.check():
            self.has_left_factoring_issue = True
            for nt, prefix in lf.common_prefixes.items():
                self.conflicts.append(
                    f"Left Factoring problem: {nt} has alternatives sharing "
                    f"common prefix \"{' '.join(prefix)}\""
                )

    def _check_first_first_and_first_follow(self):
        for nt, alts in self.grammar.productions.items():
            alt_firsts = []
            for alt in alts:
                if alt == [EPSILON]:
                    alt_firsts.append({EPSILON})
                else:
                    alt_firsts.append(self.ff.first_of_sequence(alt))

            # FIRST/FIRST conflicts
            for i in range(len(alts)):
                for j in range(i + 1, len(alts)):
                    overlap = (alt_firsts[i] - {EPSILON}) & (alt_firsts[j] - {EPSILON})
                    if overlap:
                        self.conflicts.append(
                            f"FIRST/FIRST conflict in '{nt}': "
                            f"FIRST({' '.join(alts[i])}) ∩ FIRST({' '.join(alts[j])}) "
                            f"= {{ {', '.join(sorted(overlap))} }}"
                        )

            # FIRST/FOLLOW conflicts
            for i, alt in enumerate(alts):
                if EPSILON in alt_firsts[i]:
                    follow_nt = self.ff.follow.get(nt, set())
                    for j, other_first in enumerate(alt_firsts):
                        if j == i:
                            continue
                        overlap = other_first & follow_nt
                        if overlap:
                            self.conflicts.append(
                                f"FIRST/FOLLOW conflict in '{nt}': alternative "
                                f"'{' '.join(alt)}' can derive ε, and "
                                f"FOLLOW({nt}) overlaps FIRST of another "
                                f"alternative: {{ {', '.join(sorted(overlap))} }}"
                            )

    def check(self) -> bool:
        self.conflicts = []
        self._check_left_recursion()
        self._check_left_factoring()
        self._check_first_first_and_first_follow()
        return len(self.conflicts) == 0

    def print_report(self):
        print("\n  ===== LL(1) ANALYSIS =====")
        self.ff.print_sets()
        is_ll1 = self.check()
        print()
        if is_ll1:
            print("  Grammar is LL(1)")
        else:
            print("  Grammar is NOT LL(1)")
            print("\n  Conflicts / Issues Found:")
            for c in self.conflicts:
                print(f"  - {c}")


# ─────────────────────────────────────────────
#  GRAMMAR TOOLKIT MENU  (new user-input mode driver)
# ─────────────────────────────────────────────
def _read_multiline_grammar() -> str:
    print("  Enter grammar productions, ONE PER LINE, using -> and | ")
    print("  Example:")
    print("      S -> A B")
    print("      A -> a A | ε")
    print("      B -> b")
    print("  Type END on its own line when finished:")
    lines = []
    while True:
        ln = input()
        if ln.strip().upper() == "END":
            break
        lines.append(ln)
    return "\n".join(lines)


def grammar_toolkit_menu():
    """
    Sub-menu for the new Compiler Theory Toolkit. Lets the user type a
    grammar once, then run any combination of: LMD, RMD, Left-Factoring
    Check, Left-Factoring Removal, Ambiguity Check, LL(1) Check.
    This is entirely separate from the SimpleLang analyse() pipeline.
    """
    print("\n" + "=" * 60)
    print("  COMPILER THEORY TOOLKIT — Grammar Input Mode")
    print("=" * 60)
    text = _read_multiline_grammar()
    grammar = Grammar(text)

    grammar.print_grammar("ORIGINAL GRAMMAR")
    if not grammar.is_valid():
        print("\n  Grammar could not be parsed correctly. Please check the syntax.")
        return

    while True:
        print("\n  ---- Grammar Toolkit Sub-Menu ----")
        print("  1. Leftmost Derivation (LMD)")
        print("  2. Rightmost Derivation (RMD)")
        print("  3. Left Factoring Check")
        print("  4. Left Factoring Removal")
        print("  5. Ambiguous Grammar Checker")
        print("  6. LL(1) Checker (FIRST, FOLLOW, conflicts)")
        print("  7. Re-enter a new grammar")
        print("  b. Back to main menu")

        sub = input("\n  Toolkit Choice > ").strip().lower()

        if sub == "b":
            break

        elif sub == "7":
            text = _read_multiline_grammar()
            grammar = Grammar(text)
            grammar.print_grammar("ORIGINAL GRAMMAR")
            if not grammar.is_valid():
                print("\n  Grammar could not be parsed correctly. Please check the syntax.")

        elif sub == "1":
            target = input("  Enter target string (space-separated symbols): ").strip()
            engine = DerivationEngine(grammar)
            success, steps = engine.leftmost_derivation(target)
            DerivationEngine.print_derivation("LEFTMOST DERIVATION", success, steps, target)

        elif sub == "2":
            target = input("  Enter target string (space-separated symbols): ").strip()
            engine = DerivationEngine(grammar)
            success, steps = engine.rightmost_derivation(target)
            DerivationEngine.print_derivation("RIGHTMOST DERIVATION", success, steps, target)

        elif sub == "3":
            lf = LeftFactoring(grammar)
            lf.print_check_report()

        elif sub == "4":
            lf = LeftFactoring(grammar)
            needs_it = lf.check()
            grammar.print_grammar("ORIGINAL GRAMMAR")
            if needs_it:
                factored = lf.remove()
                factored.print_grammar("FACTORED GRAMMAR")
            else:
                print("\n  Grammar already has no common prefixes — nothing to factor.")
                grammar.print_grammar("FACTORED GRAMMAR (unchanged)")

        elif sub == "5":
            target = input("  Enter target string to test for ambiguity: ").strip()
            checker = AmbiguityChecker(grammar)
            checker.print_report(target)

        elif sub == "6":
            ff = FirstFollow(grammar)
            ll1 = LL1Checker(grammar, ff)
            ll1.print_report()

        else:
            print("  Invalid choice. Enter 1-7, or b.")


# ─────────────────────────────────────────────
#  ANALYSIS DRIVER
# ─────────────────────────────────────────────
def analyse(source: str):
    print("\n" + "=" * 60)
    print("  SimpleLang Syntax Analyzer")
    print("=" * 60)

    # ── LEX ──────────────────────────────────
    lexer  = Lexer(source)
    tokens = lexer.tokenize()
    lexer.print_token_table()

    # ── PARSE ─────────────────────────────────
    parser = Parser(tokens)
    parser.parse_program()

    all_errors = lexer.lexical_errors + parser.errors
    total_tokens = len([t for t in tokens if t.token_type != TokenType.EOF])

    # ── REPORT ───────────────────────────────
    print("\n" + "=" * 60)
    print("  SYNTAX ANALYSIS REPORT")
    print("=" * 60)
    if all_errors:
        print("  STATUS: INVALID")
    else:
        print("  STATUS: VALID")

    if all_errors:
        print("\n  ERRORS FOUND:")
        print("-" * 60)
        for err in all_errors:
            print(f"  {err}")

    print("\n" + "-" * 60)
    print("  STATISTICS")
    print("-" * 60)
    print(f"  {'Total Tokens':<25} {total_tokens}")
    print(f"  {'Declarations':<25} {parser.stat_declarations}")
    print(f"  {'Assignments':<25} {parser.stat_assignments}")
    print(f"  {'Functions':<25} {parser.stat_functions}")
    print(f"  {'Function Calls':<25} {parser.stat_function_calls}")
    print(f"  {'If Statements':<25} {parser.stat_if_stmts}")
    print(f"  {'While Loops':<25} {parser.stat_while_loops}")
    print(f"  {'For Loops':<25} {parser.stat_for_loops}")
    print(f"  {'Returns':<25} {parser.stat_returns}")
    print(f"  {'Total Errors':<25} {len(all_errors)}")
    print("=" * 60)

    return len(all_errors) == 0


# ─────────────────────────────────────────────
#  INTERACTIVE MAIN
# ─────────────────────────────────────────────
TEST_PROGRAMS = {
    "1": (
        "Test 1 – Valid program (all constructs)",
        """\
int x;
bool flag;
string name;

x = 5;
flag = true;

if (x < 10) {
    x = x + 1;
}

while (x < 20) {
    x = x + 2;
}

for (x = 0; x < 5; x = x + 1) {
    flag = false;
}

int add(int a, int b) {
    return a + b;
}

int main(void v) {
    int result;
    result = add(5, 3);
    return result;
}
""",
    ),
    "2": (
        "Test 2 – Missing semicolon",
        """\
int x;
x = 5
if (x < 10) {
    x = x + 1;
}
""",
    ),
    "3": (
        "Test 3 – Missing closing brace",
        """\
int y;
y = 0;
while (y < 5) {
    y = y + 1;
""",
    ),
    "4": (
        "Test 4 – Invalid assignment expression",
        """\
int z;
z = ;
""",
    ),
    "5": (
        "Test 5 – Invalid function declaration",
        """\
int (int a, int b) {
    return a + b;
}
""",
    ),
}


def main():
    print("╔══════════════════════════════════════════════════════════╗")
    print("║      SimpleLang Syntax Analyzer – CCP Project            ║")
    print("╠══════════════════════════════════════════════════════════╣")
    print("║  1. Enter code manually                                  ║")
    print("║  2. Run built-in Test Case 1 (Valid – all constructs)    ║")
    print("║  3. Run built-in Test Case 2 (Missing semicolon)         ║")
    print("║  4. Run built-in Test Case 3 (Missing closing brace)     ║")
    print("║  5. Run built-in Test Case 4 (Invalid expression)        ║")
    print("║  6. Run built-in Test Case 5 (Invalid function decl)     ║")
    print("║  7. Run ALL test cases                                   ║")
    print("║  8. Compiler Theory Toolkit (LMD/RMD/LeftFactor/LL1/...) ║")
    print("║  q. Quit                                                 ║")
    print("╚══════════════════════════════════════════════════════════╝")

    while True:
        choice = input("\nChoice: ").strip().lower()

        if choice == "q":
            print("Goodbye!")
            break

        elif choice == "1":
            print("Enter your SimpleLang source code.")
            print("Type END on a new line when done:")
            lines = []
            while True:
                line = input()
                if line.strip().upper() == "END":
                    break
                lines.append(line)
            source = "\n".join(lines)
            analyse(source)

        elif choice in ("2", "3", "4", "5", "6"):
            test_key = str(int(choice) - 1)
            title, src = TEST_PROGRAMS[test_key]
            print(f"\n{'='*60}")
            print(f"  {title}")
            print(f"{'='*60}")
            print("  Source Code:")
            print("-" * 60)
            for i, ln in enumerate(src.strip().splitlines(), 1):
                print(f"  {i:3}: {ln}")
            analyse(src)

        elif choice == "7":
            for key in sorted(TEST_PROGRAMS):
                title, src = TEST_PROGRAMS[key]
                print(f"\n{'#'*60}")
                print(f"  {title}")
                print(f"{'#'*60}")
                print("  Source Code:")
                for i, ln in enumerate(src.strip().splitlines(), 1):
                    print(f"  {i:3}: {ln}")
                analyse(src)
                input("\n  Press ENTER to continue...")

        elif choice == "8":
            grammar_toolkit_menu()

        else:
            print("Invalid choice. Please enter 1-8 or q.")


if __name__ == "__main__":
    main()