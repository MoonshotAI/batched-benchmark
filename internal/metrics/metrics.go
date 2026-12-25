package metrics

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"time"

	"batched-benchmark/internal/client"
	"batched-benchmark/internal/workload"
)

type PrefillReport struct {
	CaseID      int                    `json:"case"`
	NumGPUs     int                    `json:"num_gpus"`
	Prompt      int                    `json:"prompt_tokens"`
	Prefix      int                    `json:"num_prefix_tokens"`
	Suffix      int                    `json:"suffix_tokens"`
	Concurrency int                    `json:"concurrency"`
	Requests    int                    `json:"num_request"`
	Valid       bool                   `json:"valid"`
	Reason      string                 `json:"reason,omitempty"`
	Results     []client.PrefillResult `json:"requests,omitempty"`
	Duration    time.Duration          `json:"elapsed_ns"`
	TPS         *float64               `json:"prefill_tps"`
	PerGPU      *float64               `json:"prefill_tps_per_gpu"`
}

// SummarizePrefill counts every nominal suffix over the whole run.
func SummarizePrefill(c workload.Case, numGPUs int, results []client.PrefillResult, err error) PrefillReport {
	r := PrefillReport{
		CaseID: c.ID, Prompt: c.Prompt, Prefix: c.Prefix, Suffix: c.Prompt - c.Prefix,
		Concurrency: c.Concurrency, Requests: c.Requests, Results: results, NumGPUs: numGPUs,
	}
	if err != nil {
		r.Reason = err.Error()
		return r
	}
	if len(results) == 0 || len(results) != c.Requests {
		r.Reason = "incomplete prefill run"
		return r
	}
	first, last := results[0].Start, results[0].End
	for _, req := range results {
		first = min(first, req.Start)
		last = max(last, req.End)
	}
	r.Duration = last - first
	if r.Duration <= 0 {
		r.Reason = "empty measurement interval"
		return r
	}
	tps := float64(c.Requests) * float64(r.Suffix) / r.Duration.Seconds()
	perGPU := tps / float64(numGPUs)
	r.TPS, r.PerGPU, r.Valid = &tps, &perGPU, true
	return r
}

// Invalid cases have null throughput.
type DecodeReport struct {
	Index int `json:"case"`
	workload.Case
	NumGPUs    int           `json:"num_gpus"`
	SpecN      int           `json:"spec_n"`
	LastID     int           `json:"last_token_id"`
	Valid      bool          `json:"valid"`
	Reason     string        `json:"reason,omitempty"`
	Failed     int           `json:"num_failed"`
	Windows    int           `json:"windows"`
	Duration   time.Duration `json:"window_ns"`
	Tokens     int64         `json:"window_tokens"`
	TPS        *float64      `json:"decode_tps"`
	PerGPU     *float64      `json:"decode_tps_per_gpu"`
	PerRequest *float64      `json:"tps_per_request"`
}

// SummarizeDecode counts tokens in the single window shared by all C streams.
func SummarizeDecode(c workload.Case, numGPUs, specN int, results []client.DecodeResult) DecodeReport {
	s := DecodeReport{Index: c.ID, Case: c, NumGPUs: numGPUs, SpecN: specN, LastID: client.LastTokenID}
	for _, r := range results {
		if r.Failure != "" {
			s.Failed++
		}
	}
	if s.Failed > 0 {
		s.Reason = "request failures"
		return s
	}
	if c.Concurrency < 1 || c.Requests != c.Concurrency || len(results) != c.Concurrency {
		s.Reason = "expected exactly one request per concurrent stream"
		return s
	}
	start, end := time.Duration(0), time.Duration(1<<63-1)
	for _, r := range results {
		if len(r.Events) < 2 {
			s.Reason = "no full-concurrency decode window"
			return s
		}
		start = max(start, r.Events[0].At)
		end = min(end, r.Events[len(r.Events)-1].At)
	}
	if start >= end {
		s.Reason = "no full-concurrency decode window"
		return s
	}
	// Count exactly (start, end] using cumulative counts.
	for _, r := range results {
		at := func(t time.Duration) int {
			i := sort.Search(len(r.Events), func(i int) bool { return r.Events[i].At > t })
			return r.Events[i-1].Total
		}
		s.Tokens += int64(at(end) - at(start))
	}
	if s.Tokens == 0 {
		s.Reason = "no tokens in decode window"
		return s
	}
	s.Duration = end - start
	s.Windows = 1
	tps := float64(s.Tokens) / s.Duration.Seconds()
	perGPU := tps / float64(numGPUs)
	perRequest := tps / float64(c.Concurrency)
	s.TPS = &tps
	s.PerGPU = &perGPU
	s.PerRequest = &perRequest
	s.Valid = true
	return s
}

// CreateSummary creates missing parents but never reuses an existing run.
func CreateSummary(out string) (*os.File, error) {
	out = filepath.Clean(out)
	if err := os.MkdirAll(filepath.Dir(out), 0755); err != nil {
		return nil, err
	}
	if err := os.Mkdir(out, 0755); err != nil {
		return nil, err
	}
	return os.OpenFile(filepath.Join(out, "summary.jsonl"), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0644)
}

// SaveEvents writes one compact record per non-empty token event in request order.
// Counts in requests.jsonl delimit the slices, including failed requests.
func SaveEvents(out string, index int, results []client.DecodeResult) error {
	dir := filepath.Join(out, fmt.Sprintf("case-%03d", index))
	if err := os.Mkdir(dir, 0755); err != nil {
		return err
	}
	meta, err := os.Create(filepath.Join(dir, "requests.jsonl"))
	if err != nil {
		return err
	}
	defer meta.Close()
	events, err := os.Create(filepath.Join(dir, "events.bin"))
	if err != nil {
		return err
	}
	defer events.Close()
	buf := bufio.NewWriterSize(events, 1<<20)
	enc := json.NewEncoder(meta)
	var record [12]byte
	for _, r := range results {
		if err := enc.Encode(r); err != nil {
			return err
		}
		for _, e := range r.Events {
			binary.LittleEndian.PutUint64(record[:8], uint64(e.At))
			binary.LittleEndian.PutUint32(record[8:], uint32(e.Total))
			if _, err := buf.Write(record[:]); err != nil {
				return err
			}
		}
	}
	return buf.Flush()
}
