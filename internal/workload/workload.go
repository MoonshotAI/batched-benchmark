package workload

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
)

type Case struct {
	ID          int `json:"-"`
	Prompt      int `json:"prompt_tokens"`
	Prefix      int `json:"num_prefix_tokens,omitempty"`
	Output      int `json:"output_tokens,omitempty"`
	Concurrency int `json:"concurrency"`
	Requests    int `json:"num_request"`
}

func readJSON(file string, target any) error {
	f, err := os.Open(file)
	if err != nil {
		return err
	}
	defer f.Close()
	d := json.NewDecoder(f)
	d.DisallowUnknownFields()
	if err := d.Decode(target); err != nil {
		return err
	}
	if d.Decode(new(any)) != io.EOF {
		return errors.New("unexpected trailing data")
	}
	return nil
}

func Load(file string, prefill bool) ([]Case, error) {
	var cases []Case
	if err := readJSON(file, &cases); err != nil {
		return nil, err
	}
	if len(cases) == 0 {
		return nil, errors.New("empty workload")
	}
	for i, c := range cases {
		cases[i].ID = i + 1
		if c.Prompt < 1 || c.Concurrency < 1 || c.Prefix < 0 || c.Prefix >= c.Prompt ||
			(prefill && c.Output != 0) || (!prefill && (c.Output < 2 || c.Prefix != 0)) {
			return nil, fmt.Errorf("invalid workload at case %d", i+1)
		}
		if prefill {
			if c.Concurrency > math.MaxInt/16 || c.Requests != 16*c.Concurrency {
				return nil, fmt.Errorf("prefill requires num_request = 16 * concurrency at case %d", i+1)
			}
		} else if c.Requests != c.Concurrency {
			return nil, fmt.Errorf("decode requires num_request = concurrency at case %d", i+1)
		}
	}
	return cases, nil
}

func GenerateDecode(file string, out io.Writer) error {
	var rows []struct {
		Prompt int  `json:"prompt_tokens"`
		Limit  *int `json:"max_concurrency"`
	}
	if err := readJSON(file, &rows); err != nil {
		return err
	}
	limits := make(map[int]int)
	for _, row := range rows {
		if _, dup := limits[row.Prompt]; dup || row.Limit == nil || *row.Limit < 0 || *row.Limit > math.MaxInt/4 {
			return fmt.Errorf("invalid or duplicate capacity for %d", row.Prompt)
		}
		limits[row.Prompt] = *row.Limit
	}
	var cases []Case
	for _, prompt := range []int{8000, 32000, 128000, 256000, 512000, 1000000} {
		limit, ok := limits[prompt]
		if !ok {
			return fmt.Errorf("missing capacity for %d (use 0 if unsupported)", prompt)
		}
		delete(limits, prompt)
		for c := 1; c <= limit; c = min(c*2, limit) {
			cases = append(cases, Case{Prompt: prompt, Output: 4096, Concurrency: c, Requests: c})
			if c == limit {
				break
			}
		}
	}
	if len(limits) != 0 || len(cases) == 0 {
		return errors.New("unexpected context length or no supported cases")
	}
	enc := json.NewEncoder(out)
	enc.SetIndent("", "  ")
	return enc.Encode(cases)
}
