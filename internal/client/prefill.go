package client

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"net/http"
	"runtime"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"batched-benchmark/internal/workload"
)

// PrefillResult records the client-visible boundaries of one measured request.
type PrefillResult struct {
	Status  int           `json:"http_status"`
	Failure string        `json:"error,omitempty"`
	Start   time.Duration `json:"start_ns"`
	End     time.Duration `json:"end_ns"`
	Cached  *int          `json:"cached_tokens"`
	Prompt  *int          `json:"prompt_tokens"`
}

func postPrefill(h *http.Client, req *http.Request) ([]byte, int, error) {
	resp, err := h.Do(req)
	if err != nil {
		return nil, 0, transportError(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, resp.StatusCode, fmt.Errorf("prefill HTTP %d", resp.StatusCode)
	}
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, resp.StatusCode, transportError(err)
	}
	return data, resp.StatusCode, nil
}

// Prefill keeps up to 2C requests in flight, replenishing each completed POST.
func (t Target) Prefill(p workload.Case) ([]PrefillResult, error) {
	const tokenRange = 31000
	if p.Concurrency > tokenRange {
		return nil, errors.New("not enough distinct first tokens for this concurrency")
	}
	width := 2 * p.Concurrency
	h := newClient(width)
	defer h.CloseIdleConnections()
	ctx, cancel := context.WithCancelCause(context.Background())
	defer cancel(nil)

	// Serialize all 16C prompts before timing, reusing one ID buffer per worker.
	requests := make([]*http.Request, p.Requests)
	offset := rand.IntN(tokenRange)
	workers := min(width, runtime.GOMAXPROCS(0), 6)
	var wg sync.WaitGroup
	wg.Add(workers)
	for w := range workers {
		go func() {
			defer wg.Done()
			ids := make([]int, p.Prompt)
			for i := w; i < len(requests) && ctx.Err() == nil; i += workers {
				ids[0] = 1000 + (offset+i)%tokenRange
				for j := 1; j < len(ids); j++ {
					ids[j] = 1000 + rand.IntN(tokenRange)
				}
				req, err := t.newPost(ctx, map[string]any{
					"prompt": ids, "max_tokens": 1, "stream": false,
				})
				if err != nil {
					cancel(err)
					return
				}
				req.Header.Set("Accept", "application/json")
				req.Header.Set("X-Benchmark-Prefix-Length", strconv.Itoa(p.Prefix))
				req.Header.Set("X-Benchmark-Concurrency", strconv.Itoa(p.Concurrency))
				requests[i] = req
			}
		}()
	}
	wg.Wait()
	if err := context.Cause(ctx); err != nil {
		return nil, err
	}

	results := make([]PrefillResult, p.Requests)
	var next atomic.Int64
	start := make(chan struct{})
	var origin time.Time
	wg.Add(width)
	for range width {
		go func() {
			defer wg.Done()
			<-start
			for ctx.Err() == nil {
				i := int(next.Add(1)) - 1
				if i >= len(requests) {
					return
				}
				r := &results[i]
				r.Start = time.Since(origin)
				data, status, err := postPrefill(h, requests[i])
				r.End = time.Since(origin)
				r.Status = status
				if err == nil {
					err = r.checkUsage(data, p)
				}
				if err != nil {
					r.Failure = err.Error()
					cancel(fmt.Errorf("request %d: %w", i+1, err))
					return
				}
			}
		}()
	}
	origin = time.Now()
	close(start)
	wg.Wait()
	return results, context.Cause(ctx)
}

func (r *PrefillResult) checkUsage(data []byte, p workload.Case) error {
	var response struct {
		Usage struct {
			Prompt  *int `json:"prompt_tokens"`
			Details struct {
				Cached *int `json:"cached_tokens"`
			} `json:"prompt_tokens_details"`
		} `json:"usage"`
	}
	if json.Unmarshal(data, &response) != nil {
		return errors.New("invalid completion response")
	}
	r.Prompt, r.Cached = response.Usage.Prompt, response.Usage.Details.Cached
	if r.Prompt == nil || r.Cached == nil {
		return errors.New("missing usage.prompt_tokens or usage.prompt_tokens_details.cached_tokens")
	}
	if *r.Prompt != p.Prompt || *r.Cached < 0 || *r.Cached > p.Prefix {
		return errors.New("unexpected prompt or cached token count")
	}
	return nil
}
