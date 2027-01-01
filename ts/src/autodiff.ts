type Backward = (grad: number) => void;

export class Value {
  data: number;
  grad = 0;
  #pending = 0;
  readonly #parents: readonly Value[];
  readonly #backward: Backward;

  constructor(data: number, parents: readonly Value[] = [], backward: Backward = () => {}) {
    this.data = data;
    this.#parents = parents;
    this.#backward = backward;
  }

  static of(x: Value | number): Value {
    return x instanceof Value ? x : new Value(x);
  }

  add(other: Value | number): Value {
    const b = Value.of(other);
    return new Value(this.data + b.data, [this, b], (grad) => {
      this.#pending += grad;
      b.#pending += grad;
    });
  }

  mul(other: Value | number): Value {
    const b = Value.of(other);
    return new Value(this.data * b.data, [this, b], (grad) => {
      this.#pending += grad * b.data;
      b.#pending += grad * this.data;
    });
  }

  pow(exponent: number): Value {
    return new Value(this.data ** exponent, [this], (grad) => {
      this.#pending += grad * exponent * this.data ** (exponent - 1);
    });
  }

  exp(): Value {
    const out = Math.exp(this.data);
    return new Value(out, [this], (grad) => {
      this.#pending += grad * out;
    });
  }

  log(): Value {
    return new Value(Math.log(this.data), [this], (grad) => {
      this.#pending += grad / this.data;
    });
  }

  tanh(): Value {
    const out = Math.tanh(this.data);
    return new Value(out, [this], (grad) => {
      this.#pending += grad * (1 - out * out);
    });
  }

  relu(): Value {
    return new Value(Math.max(0, this.data), [this], (grad) => {
      this.#pending += this.data > 0 ? grad : 0;
    });
  }

  neg(): Value {
    return this.mul(-1);
  }

  sub(other: Value | number): Value {
    return this.add(Value.of(other).neg());
  }

  div(other: Value | number): Value {
    return this.mul(Value.of(other).pow(-1));
  }

  sigmoid(): Value {
    return this.neg().exp().add(1).pow(-1);
  }

  /** Every node this value depends on, each one after all of its parents. */
  topologicalOrder(): Value[] {
    const order: Value[] = [];
    const visited = new Set<Value>([this]);
    const stack: { node: Value; next: number }[] = [{ node: this, next: 0 }];
    while (stack.length > 0) {
      const top = stack[stack.length - 1];
      if (top.next < top.node.#parents.length) {
        const parent = top.node.#parents[top.next++];
        if (!visited.has(parent)) {
          visited.add(parent);
          stack.push({ node: parent, next: 0 });
        }
      } else {
        order.push(top.node);
        stack.pop();
      }
    }
    return order;
  }

  /** Adds ∂this/∂node to the grad of every node in the graph. */
  backward(): void {
    const order = this.topologicalOrder().reverse();
    this.#pending = 1;
    for (const node of order) {
      const passGradient = node.#pending;
      node.#pending = 0;
      node.grad += passGradient;
      node.#backward(passGradient);
    }
  }
}

export function sum(values: readonly Value[]): Value {
  return values.reduce((total, value) => total.add(value));
}
