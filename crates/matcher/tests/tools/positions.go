// Makes fzf tell which bytes of each matching line it highlights. Copy this
// file to src/ in fzf's source and build fzf. Then
//
//	FZF_POSITIONS=1 fzf --filter QUERY [OPTIONS] < LINES
//
// prints "INDEX FROM-TO,FROM-TO..." for each match, in the original order.
package fzf

import (
	"bufio"
	"bytes"
	"fmt"
	"io"
	"os"
	"strings"
	"unicode/utf8"

	"github.com/junegunn/fzf/src/util"
	"github.com/rivo/uniseg"
)

func init() {
	if os.Getenv("FZF_POSITIONS") == "" {
		return
	}
	opts, err := ParseOptions(false, os.Args[1:])
	if err == nil {
		err = postProcessOptions(opts)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	sortCriteria = opts.Criteria
	// As in Run.
	forward, withPos := true, false
	for idx := len(opts.Criteria) - 1; idx > 0; idx-- {
		switch opts.Criteria[idx] {
		case byChunk:
			withPos = true
		case byEnd:
			forward = false
		case byBegin:
			forward = true
		case byPathname:
			withPos, forward = true, false
		}
	}
	pattern := BuildPattern(NewChunkCache(), map[string]*Pattern{}, opts.Fuzzy, opts.FuzzyAlgo, opts.Extended,
		opts.Case, opts.Normalize, forward, withPos, false, opts.Nth, opts.Delimiter, revision{},
		[]rune(*opts.Filter), map[int32]struct{}{}, 0)
	slab := util.MakeSlab(slab16Size, slab32Size)
	input, _ := io.ReadAll(os.Stdin)
	out := bufio.NewWriter(os.Stdout)
	for i, line := range bytes.Split(bytes.TrimSuffix(input, []byte("\n")), []byte("\n")) {
		item := Item{text: util.ToChars(line)}
		item.text.Index = int32(i)
		result, offsets, pos := pattern.MatchItem(&item, true, slab)
		if result.item == nil {
			continue
		}
		// As in Terminal.printHighlighted.
		runes := item.text.ToRunes()
		lit := make([]bool, len(runes))
		if pos != nil {
			for _, p := range *pos {
				gr := uniseg.NewGraphemes(string(runes[p:]))
				w := 1
				if gr.Next() {
					w = len(gr.Runes())
				}
				offsets = append(offsets, Offset{int32(p), int32(p + w)})
			}
			offsets = offsets[len(offsets)-len(*pos):]
		}
		for _, o := range offsets {
			for j := o[0]; j < o[1]; j++ {
				lit[j] = true
			}
		}
		var ranges []string
		at, from := 0, -1
		for j := 0; j <= len(runes); j++ {
			on := j < len(runes) && lit[j]
			if on && from < 0 {
				from = at
			} else if !on && from >= 0 {
				ranges = append(ranges, fmt.Sprintf("%d-%d", from, at))
				from = -1
			}
			if j < len(runes) {
				_, size := utf8.DecodeRune(line[at:])
				at += size
			}
		}
		fmt.Fprintf(out, "%d %s\n", i, strings.Join(ranges, ","))
	}
	out.Flush()
	os.Exit(0)
}
