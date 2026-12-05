---
layout: post
title: "Sticks vs. Molded Base: Two Paths to Building Products"
date: 2025-10-02 12:00:00 -07:00
categories: [engineering, product, essays]
description: "Quick fixes can buy time to learn. The harder decision is when, and how, to build the foundation beneath them."
---

Imagine trying to stand a large, irregular rock upright on a flat plain. Its uneven base makes it wobble, so you ask a few people to hold it while you wedge sticks underneath. Add enough supports and it stays up. From a distance, the job looks finished. Up close, someone is still watching the sticks, adjusting them whenever the weight shifts, and hoping the weather stays kind.

There is another approach. Study the rock, understand where its weight rests, and build a base that fits its shape. That takes longer. While you work, people point to the other rocks already standing and ask why yours is still on the ground. The difference becomes visible later, when the supports have to bear more than they did on the day of the demonstration. I find this a useful way to think about product development, particularly the uneasy relationship between shipping quickly and building something we can keep improving.

## What the sticks buy us

A quick fix is often a sensible decision. It lets a customer finish a task, gives a team something concrete to test, or keeps a product available while a deeper problem is investigated. Early in a product's life, that speed can be essential. We may not yet understand what people need well enough to design the right foundation. A working prototype can teach us more than another month spent discussing an architecture nobody has used.

The trouble begins when temporary support becomes the operating model. A special case appears, so we add a condition. Another customer needs something slightly different, so we copy a workflow and change a few lines. A background job occasionally fails, so someone checks it every morning. Each decision has a reasonable explanation. Together, they can create a system whose apparent simplicity depends on a growing amount of invisible effort.

Consider a hypothetical product that generates customer reports. Its first version might read a spreadsheet, run a script, and email the output. For a handful of users, that could be entirely adequate. As usage grows, customers ask for different schedules, access rules, and data sources. The team adds separate scripts and manual checks. Eventually, changing one report requires remembering which other scripts share its assumptions. The feature still works, but the cost of changing it has risen. The important question is whether each patch buys useful learning or merely postpones the same problem.

## A foundation has to fit the product

The molded base represents the work of understanding what the system needs to support. That includes the domain, the users, the data, and the consequences of failure. In the reporting example, the foundation might involve a clear data model, explicit access rules, dependable job execution, and a way to verify which version of a report was actually delivered. These choices matter because they remove recurring sources of uncertainty from ordinary work.

A foundation is not necessarily a large platform or a fashionable architecture. A simple system with clear responsibilities can be easier to extend than a much larger one assembled around anticipated requirements. The rock analogy is useful here: the base must fit the rock we have. Building an elaborate foundation for an imagined product can consume the time we needed to discover what customers would use. Technical ambition earns its place when it solves a problem the product actually faces.

This work can be difficult to explain because much of its value appears as an absence. A release no longer needs three people watching it. A new customer no longer requires a custom branch. A failed job can recover without someone reconstructing its history. Those improvements deserve to be made visible. If the foundation team can only describe its progress through component diagrams and implementation milestones, leadership will struggle to connect that work to the product's needs.

## Choosing when to build

There are three broad ways to approach the transition, and the right choice depends on what we know and how much time we have. When competitive pressure is modest and the core requirements are reasonably clear, building the base first can be worthwhile. We can invest in the parts that would be expensive or risky to replace later. That still calls for small demonstrations and feedback along the way. Time away from the market is a cost even when a competitor is not immediately threatening us.

When customers need the product now, a parallel approach is often more realistic. Keep the existing version useful while a focused group builds the foundation underneath the next one. I think of this as A–B mode: one stream maintains delivery, while the other removes the constraints that are making delivery harder. The two streams need regular contact. The foundation team needs evidence from real usage, and the delivery team needs to understand which problems the new work will actually resolve.

Parallel work also needs protected capacity. If every urgent request pulls the foundation team back into patching, the organization has chosen to keep adding sticks, whatever the roadmap says. The opposite mistake is to isolate that team so completely that it produces a beautiful replacement for a product that no longer exists. A shared migration plan, a bounded first use case, and regular demonstrations against real requirements help keep both efforts connected.

The third approach is phased evolution. Replace one fragile part at a time while the product continues to run. In the reporting example, we might first give all jobs a consistent identity and status, then move scheduling behind a common interface, and later consolidate data access. Each step should leave the system easier to operate and the next change easier to make. This can be less disruptive than a complete replacement, although it requires care while old and new paths coexist. Phased evolution becomes another form of postponement if every phase adds machinery without retiring anything.

## The transition is part of the work

“Build the foundation later” becomes a useful plan only when later has a meaning. I would define the reasons for starting the transition in terms of observable costs: repeated incidents from the same cause, growing manual repair, longer lead times for ordinary changes, or customer requirements the current design cannot safely support. These signals make the decision more concrete than a general feeling that the code has become messy. They also help distinguish an urgent structural problem from an engineer's understandable wish to tidy things up.

The new foundation needs equally concrete completion criteria. Can it handle a representative workflow, including its failures? Does it preserve the required data and permissions? Can the team operate it without relying on its original builders? Can we move a small group of users, observe the result, and reverse the move if necessary? A migration deserves its own engineering effort. The product is still carrying real work while we change what holds it up.

Finally, someone has to remove the sticks. Temporary scripts, duplicate services, and manual procedures have a habit of surviving the systems meant to replace them. Until those dependencies are retired, the organization may be paying for both architectures and carrying the complexity of their interaction. A foundation project should finish with a simpler way of delivering the product, not merely another implementation sitting beside the old one.

The choice is rarely speed or stability in the abstract. It is a sequence of decisions about what we need to learn, what we can safely postpone, and which costs are becoming harder to carry. Sticks can give us time to understand the rock. A well-fitted base lets us stop spending that time holding it upright. The mistake is forgetting which job we intended each of them to do.

*Originally published on [LinkedIn](https://www.linkedin.com/pulse/sticks-vs-molded-base-two-paths-building-products-praphul-singh-3cqrc/) on October 2, 2025. Adapted for this blog.*
